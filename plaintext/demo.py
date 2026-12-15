"""Run one local image through ViT, the evidence bridge and Qwen."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import torch

from .bridge import Bridge, QUESTIONS, load_llm
from .calibrate import classify
from .generation import sentence
from .heads import restore
from .isic import encode, load_vit, pixels
from .study import with_joint


def read_image(root, path):
    if path is None:
        with ZipFile(root / "ISBI2016_ISIC_Part1_Test_Data.zip") as archive:
            path = BytesIO(archive.read("ISBI2016_ISIC_Part1_Test_Data/ISIC_0000003.jpg"))
    with Image.open(path) as im:
        return pixels(im)


@torch.inference_mode()
def predict(root, image, device, tasks, question):
    x = encode(load_vit(device), [image])
    cells, attrs = restore(root)(x)
    direct = with_joint(attrs >= 0)
    reader = Bridge(*load_llm(device))
    probe_file = root / "probes.pt"
    probes = (torch.load(probe_file, weights_only=True, map_location="cpu")
              if probe_file.exists() else {})
    print("仅供图像属性研究。画面占比不代表实际尺寸，亮度取决于拍摄条件。")
    print("视觉头记录", sentence(attrs[0] >= 0))
    for key in tasks:
        prompt, terms = QUESTIONS[key]
        state = reader.state(cells, attrs, key)
        scores = reader.lm.get_output_embeddings()(state)[0, reader.choices(terms)]
        answers = [f"视觉头 {terms[int(direct[key].item())]}",
                   f"Qwen 二选一 {terms[int(scores.argmax())]}"]
        if key in probes:
            label = classify(state.cpu(), probes[key]).item()
            answers.append(f"校准读出 {terms[int(label)]}")
        print(prompt, " / ".join(answers))
    if question:
        print("未经核验的自由生成结果", reader.describe(cells, attrs, question)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing heads.pt and optional probes.pt")
    parser.add_argument("--image", type=Path, help="defaults to a public example in the ISIC test ZIP")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--question", help="also try unconstrained local text generation")
    parser.add_argument("--tasks", choices=list(QUESTIONS), nargs="+", default=list(QUESTIONS))
    args = parser.parse_args()
    torch.set_num_threads(6)
    predict(args.root, read_image(args.root, args.image), args.device, args.tasks, args.question)
