"""Inject a spatial grid and binary concept distributions into a frozen decoder."""
import torch

from .isic import TASKS

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
CONCEPTS = {
    "area": ("面积", "小大", "面积是大还是小？"),
    "luma": ("亮度", "低高", "亮度是高还是低？"),
    "side": ("重心", "左右", "重心在左还是右？"),
}
JOINT = "large_and_bright"
QUESTIONS = {k: (CONCEPTS[k][2], CONCEPTS[k][1]) for k in TASKS}
QUESTIONS[JOINT] = ("面积大且亮度高吗？只答是或否。", "否是")


def load_llm(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    opts = dict(revision=REVISION, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(QWEN, **opts)
    lm = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32, **opts)
    return tok, lm.to(device).eval().requires_grad_(False)


def mix(prob, codebook):
    """Return a convex combination of two token embeddings for every probability."""
    return codebook[0] + prob.unsqueeze(-1) * (codebook[1] - codebook[0])


class Bridge:
    def __init__(self, tokenizer, lm):
        self.tok, self.lm = tokenizer, lm
        self.embed = lm.get_input_embeddings()

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def choices(self, words):
        ids = [self.ids(w) for w in words]
        if len(ids) != 2 or any(len(row) != 1 for row in ids) or ids[0] == ids[1]:
            raise ValueError("each answer needs a distinct single-token code")
        return torch.tensor([row[0] for row in ids], device=self.embed.weight.device)

    def inputs(self, cells, attrs, question, mode="full", instruction="根据记录回答问题，只输出一个字。"):
        if mode not in {"full", "grid", "heads", "blank"}:
            raise ValueError(mode)
        b = len(cells)
        if cells.shape != (b, 16) or attrs.shape != (b, len(TASKS)):
            raise ValueError("unexpected evidence dimensions")
        device = self.embed.weight.device

        def text(s):
            return self.embed(torch.tensor(self.ids(s), device=device)).expand(b, -1, -1)

        def signal(logits, words, enabled):
            if not enabled:
                return text("?").expand(b, logits.size(1), -1)
            return mix(logits.to(device).sigmoid(), self.embed(self.choices(words)))

        # Reserve a fixed-length block independent of the visual evidence.
        marker = "<<MEDVEIL>>"
        messages = [{"role": "system", "content": instruction},
                    {"role": "user", "content": marker + "\n" + question}]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prefix, suffix = prompt.split(marker, 1)
        parts = [text(prefix + "区域网格："),
                 signal(cells, "01", mode in {"grid", "full"})]
        for j, key in enumerate(TASKS):
            name, words, _ = CONCEPTS[key]
            parts.extend((text("\n" + name + "："),
                          signal(attrs[:, j:j+1], words, mode in {"heads", "full"})))
        return torch.cat([*parts, text(suffix)], dim=1)

    @torch.inference_mode()
    def describe(self, cells, attrs, question):
        instruction = ("只描述记录中的区域面积占比、亮度和重心位置。用一句中文回答。"
                       "面积大指占图至少20%。不推断实际尺寸、疾病或治疗。没有依据就回答无法判断。")
        x = self.inputs(cells, attrs, question, instruction=instruction)
        mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.long)
        ids = self.lm.generate(inputs_embeds=x, attention_mask=mask, do_sample=False,
                               max_new_tokens=48, pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(ids, skip_special_tokens=True)

    @torch.inference_mode()
    def state(self, cells, attrs, task, mode="full"):
        question, _ = QUESTIONS[task]
        emb = self.inputs(cells, attrs, question, mode)
        return self.lm.model(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -1]

    @torch.inference_mode()
    def answer(self, cells, attrs, task, mode="full"):
        _, words = QUESTIONS[task]
        scores = self.lm.get_output_embeddings()(self.state(cells, attrs, task, mode))
        # Report both restricted choice and exact unconstrained first token.
        choices = self.choices(words)
        picked = scores[:, choices].argmax(1)
        free = scores.argmax(1)
        return picked.cpu(), free.cpu(), choices.cpu()
