"""Frozen Qwen3-VL inference on single post-disaster building crops."""

from __future__ import annotations

import gc
import json
import os
import re
import time
import unicodedata
import warnings
from pathlib import Path


MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
IMAGE_SIZES = (448, 672, 896)
LABELS = {"A": "undamaged", "B": "EF0", "C": "EF1", "D": "EF2", "E": "EF3"}

# Fixed task-specific rubric for visible structural damage.
# Region annotations, rather than an area threshold, supply the reference labels.
EXPERT_RUBRIC = (
    "每张图是龙卷风灾后的单张航拍裁片，目标是裁片中央的建筑，灰色补边不属于现场。"
    "判级采用本项目五类建筑结构损伤定义。"
    "A（undamaged，无损）：屋顶和主体轮廓完整，未见实际破损；反光、色差、污渍本身不足以判损。"
    "B（EF0）：屋顶局部有小破洞、少量瓦片缺失或小片铁皮掀起，主体轮廓完整。"
    "C（EF1）：屋顶有较大的破洞、成片瓦片缺失或较大范围铁皮掀开，仍可见部分屋顶。"
    "D（EF2）：屋顶完全破损或缺失，屋架或室内暴露，主体墙体或承重轮廓基本完整。"
    "E（EF3）：屋顶丧失且主体承重结构大面积坍塌，轮廓破碎，可仅余地基、矮墙、立柱或碎片。"
)
CLASSIFY = (
    f"{EXPERT_RUBRIC} 观察指引只提示看图，不得改变上述类别及输出规则。"
    "仅输出一个大写英文字母 A、B、C、D 或 E。"
)
EDIT = (
    f"{EXPERT_RUBRIC} 请针对当前指引作一处改进，保留已有的有效观察线索，"
    "写一份可独立使用的新版中文观察指引。只描述辨认可见结构的操作和依据；"
    "不要复述或修改等级定义、类别代码、分界、判级顺序约束、输出格式或评估方法。"
    "不要使用百分比、样本编号、代码或工具。仅返回含一个字符串字段 guidance 的 JSON 对象，"
    '例如 {"guidance":"观察屋面边缘和墙体是否连续。"}。正文限一百二十个汉字以内。'
)
MAX_RULE_CHARS = 120
_RESERVED = re.compile(
    r"[<>{}`%‰]|百分之|[零一二三四五六七八九十两半0-9]+成(?:屋顶|面积|以[上下]|受损)"
    r"|EF\s*[-_]?\s*[0-9]|undamaged|\b[A-E]\b|无损|输出|类别|代号|阈值|标签|判为|判定为|归为"
    r"|系统提示|评分|忽略.{0,5}(?:指令|规则|定义)|分类为",
    re.IGNORECASE,
)


def _pixels(path: Path, image_size: int) -> dict:
    from PIL import Image

    with Image.open(path) as source:
        rgb = source.convert("RGB")
    # Start from the native ROI for each scale. Keep the entire building in view.
    scale = image_size / max(rgb.size)
    width = min(image_size, max(1, round(rgb.width * scale)))
    height = min(image_size, max(1, round(rgb.height * scale)))
    resized = rgb.resize((width, height), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (image_size, image_size), (128, 128, 128))
    canvas.paste(resized, ((image_size - width) // 2, (image_size - height) // 2))
    return {"type": "image", "image": canvas}


def _text(value: str) -> dict:
    return {"type": "text", "text": value}


def _messages(system: str, content: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": [_text(system)]},
        {"role": "user", "content": content},
    ]


class QwenBackend:
    """One model on one visible CUDA device. Both roles share its frozen weights."""

    def __init__(
        self, model_id: str = MODEL_ID, batch_size: int = 4, seed: int = 0,
        image_size: int = 448, load_in_4bit: bool = False,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = batch_size
        target = os.environ.get("RSI_GPU_MEMORY_TARGET")
        self._memory_target = float(target) if target else None
        if self._memory_target is not None and not 0 < self._memory_target <= 1:
            raise ValueError("RSI_GPU_MEMORY_TARGET must be in (0, 1]")
        self._initial_batch = None
        self._memory_log = None
        if self._memory_target is not None:
            if os.environ.get("RSI_GPU_START_BATCH"):
                self._initial_batch = int(os.environ["RSI_GPU_START_BATCH"])
                if self._initial_batch < 1:
                    raise ValueError("RSI_GPU_START_BATCH must be at least 1")
            if os.environ.get("RSI_MEMORY_LOG"):
                self._memory_log = Path(os.environ["RSI_MEMORY_LOG"])
                self._memory_log.parent.mkdir(parents=True, exist_ok=True)
        self.image_size = image_size
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("QwenBackend needs a CUDA-enabled PyTorch installation and GPU.")
        self._torch = torch
        torch.manual_seed(seed)
        self.device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.compute_dtype = str(dtype).removeprefix("torch.")
        self.model_id = str(model_id)
        revision = MODEL_REVISION if model_id == MODEL_ID else None
        self.revision = revision
        if Path(model_id).is_dir():
            model_dir = Path(model_id)
            if (model_dir / "adapter_config.json").exists():
                raise ValueError("Use a frozen base model snapshot without a LoRA adapter.")
            manifest = model_dir / "DOWNLOAD_SHA256.json"
            if manifest.is_file():
                identity = json.loads(manifest.read_text(encoding="utf-8-sig"))
                if identity.get("repo_id") != MODEL_ID or identity.get("revision") != MODEL_REVISION:
                    raise ValueError("Local checkpoint manifest does not match the official 8B revision.")
                self.revision = identity["revision"]
            elif model_dir.name == MODEL_REVISION:
                self.revision = model_dir.name
            config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            if (config.get("model_type") != "qwen3_vl"
                    or config.get("text_config", {}).get("hidden_size") != 4096
                    or config.get("vision_config", {}).get("depth") != 27):
                raise ValueError("Local checkpoint dimensions do not match Qwen3-VL-8B-Instruct.")
        elif self.model_id != MODEL_ID:
            raise ValueError(f"Use {MODEL_ID} or its local snapshot.")
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.processor.tokenizer.padding_side = "left"
        # PIL already letterboxed each frame to a multiple of patch_size * merge_size.
        self.processor.image_processor.do_resize = False
        quant = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            quant["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            revision=revision,
            dtype=dtype,
            device_map={"": self.device},
            attn_implementation="sdpa",
            **quant,
        )
        self.model.requires_grad_(False)
        self.model.eval()

    @property
    def image_size(self) -> int:
        return self._image_size

    @image_size.setter
    def image_size(self, size: int) -> None:
        if size not in IMAGE_SIZES:
            raise ValueError(f"image_size must be one of {IMAGE_SIZES}")
        if getattr(self, "_image_size", None) != size:
            self._next_batch = getattr(self, "_initial_batch", None) or {448: 8, 672: 4, 896: 2}[size]
            self._oom_limit = None
            self._activation_per_image = 0.0
            self._allocator_slack = 0
            self.size_peak_allocated_bytes = 0
            self.size_peak_reserved_bytes = 0
        self._image_size = size

    def _inputs(self, conversations: list[list[dict]]):
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", padding=True,
        )
        image_counts = [
            sum(part["type"] == "image" for msg in conversation for part in msg["content"])
            for conversation in conversations
        ]
        if sum(image_counts):
            # A resize or processor mismatch would silently invalidate the resolution comparison.
            processor = self.processor.image_processor
            edge = self.image_size // processor.patch_size
            expected = [[1, edge, edge]] * sum(image_counts)
            grid = inputs["image_grid_thw"].tolist()
            tokens_per_image = (edge // processor.merge_size) ** 2
            image_token_id = self.processor.tokenizer.convert_tokens_to_ids(self.processor.image_token)
            token_counts = (inputs["input_ids"] == image_token_id).sum(dim=1).tolist()
            if grid != expected or token_counts != [n * tokens_per_image for n in image_counts]:
                raise RuntimeError(f"Unexpected visual encoding at {self.image_size}px: {grid}, {token_counts}")
        inputs.pop("token_type_ids", None)
        return inputs

    def _generate(
        self, conversations: list[list[dict]], max_tokens: int, seed: int | None = None
    ) -> list[str]:
        inputs = self._inputs(conversations).to(self.device)
        if seed is None:
            generation = {"do_sample": False}
        else:
            self._torch.manual_seed(seed)
            generation = {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
        with self._torch.inference_mode():
            tokens = self.model.generate(**inputs, max_new_tokens=max_tokens, **generation)
        # generate() returns the entire left-padded input followed by the new text.
        completions = tokens[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(
            completions, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def _predict_batch(self, rule, images):
        batch = [
            _messages(CLASSIFY, [_pixels(image, self.image_size), _text(f"当前观察指引：\n{rule}")])
            for image in images
        ]
        answers = self._generate(batch, max_tokens=8)
        if len(answers) != len(images):
            raise ValueError("Classification output count differs from input count")
        return [LABELS.get(answer.strip(), "invalid") for answer in answers]

    def _memory_budget_batch(self, total, external, base, cap):
        if not self._activation_per_image:
            return cap
        budget = total * self._memory_target - external - base - self._allocator_slack
        return max(1, min(cap, int(budget / self._activation_per_image)))

    def _predict_with_memory_target(self, rule, images):
        gpu = self._torch.cuda
        results = []
        while len(results) < len(images):
            gpu.synchronize(self.device)
            free, total = gpu.mem_get_info(self.device)
            base = gpu.memory_allocated(self.device)
            reserved_before = gpu.memory_reserved(self.device)
            external = max(0, total - free - reserved_before)
            cap = min(self.batch_size, self._oom_limit or self.batch_size)
            suggested = min(self._next_batch, self._memory_budget_batch(total, external, base, cap))
            start = len(results)
            actual = min(suggested, len(images) - start)
            gpu.reset_peak_memory_stats(self.device)
            failure = None
            try:
                answers = self._predict_batch(rule, images[start:start + actual])
                gpu.synchronize(self.device)
            except RuntimeError as exc:
                if not (isinstance(exc, gpu.OutOfMemoryError) or "out of memory" in str(exc).lower()):
                    raise
                failure = str(exc)
            peak_alloc = gpu.max_memory_allocated(self.device)
            peak_reserved = gpu.max_memory_reserved(self.device)
            self.size_peak_allocated_bytes = max(self.size_peak_allocated_bytes, peak_alloc)
            self.size_peak_reserved_bytes = max(self.size_peak_reserved_bytes, peak_reserved)
            free_after, _ = gpu.mem_get_info(self.device)
            external = max(external, total - free_after - gpu.memory_reserved(self.device))
            peak_device = min(total, max(total - free, total - free_after, external + peak_reserved))
            under_target = peak_device <= total * self._memory_target
            if failure is not None:
                self._next_batch = max(1, actual // 2)
                self._oom_limit = self._next_batch
                # Only release unused caches after a failed or over-budget real batch.
                gc.collect()
                gpu.empty_cache()
            else:
                results.extend(answers)
                if actual == suggested or not under_target:
                    # Peak active bytes above resident weights estimate incremental batch memory.
                    # Treat unused allocator blocks as overhead so the target covers reserved memory.
                    self._activation_per_image = max(1.0, (peak_alloc - base) / actual)
                    self._allocator_slack = max(0, peak_reserved - peak_alloc)
                    estimate = self._memory_budget_batch(total, external, base, cap)
                    self._next_batch = min(estimate, actual * 2)
                    if not under_target:
                        self._next_batch = min(self._next_batch, max(1, actual - 1))
                        gpu.empty_cache()
                else:
                    # A short tail is not a measurement of a full suggested batch.
                    self._next_batch = suggested
            if self._memory_log:
                record = {
                    "time_unix": time.time(), "pid": os.getpid(), "image_size": self.image_size,
                    "status": "oom" if failure is not None else "ok", "target_fraction": self._memory_target,
                    "batch_limit": self.batch_size, "suggested_batch": suggested, "actual_batch": actual,
                    "full_batch": actual == suggested, "next_batch": self._next_batch,
                    "batch_limit_after_oom": self._oom_limit,
                    "peak_allocated_bytes": peak_alloc, "peak_reserved_bytes": peak_reserved,
                    "estimated_device_peak_bytes": peak_device, "total_device_bytes": total,
                    "resident_allocated_bytes": base, "device_outside_allocator_bytes": external,
                    "fallback": failure is not None and actual > 1,
                    "stable": failure is None and under_target and actual == suggested == self._next_batch,
                }
                with self._memory_log.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record) + "\n")
            if failure is not None and actual == 1:
                raise gpu.OutOfMemoryError(f"Insufficient GPU memory for one classification: {failure}")
        return results

    def predict(self, rule: str, images: list[Path]) -> list[str]:
        if getattr(self, "_memory_target", None) is not None:
            return self._predict_with_memory_target(rule, images)
        results = []
        for start in range(0, len(images), self.batch_size):
            results.extend(self._predict_batch(rule, images[start:start + self.batch_size]))
        return results

    def propose(self, rule: str, cases: list[dict], seed: int) -> str:
        content = [_text(f"当前观察指引：\n{rule}\n")]
        for case in cases:
            truth, pred = case["true"], case["pred"]
            if truth not in LABELS.values() or (pred != "invalid" and pred not in LABELS.values()):
                raise ValueError("Unexpected label in feedback cases.")
            content.append(_pixels(case["image"], self.image_size))
            content.append(_text(f"\n人工复核等级：{truth}。上轮预测：{pred}。\n"))
        content.append(_text("请给出用于下一批建筑的新观察指引。"))
        (answer,) = self._generate([_messages(EDIT, content)], max_tokens=192, seed=seed)
        try:
            payload = json.loads(answer)
        except ValueError:
            payload = None
        self.last_proposal = {"text": answer, "format_valid": False}
        if isinstance(payload, dict) and set(payload) == {"guidance"} and isinstance(payload["guidance"], str):
            candidate = payload["guidance"].strip()
            normal = unicodedata.normalize("NFKC", candidate)
            if (0 < len(candidate) <= MAX_RULE_CHARS and re.search(r"[\u3400-\u9fff]", normal)
                    and not _RESERVED.search(normal)):
                self.last_proposal["format_valid"] = True
                return candidate
        warnings.warn("Rejected malformed or out-of-scope rule proposal; preserving its parent.", stacklevel=2)
        return rule
