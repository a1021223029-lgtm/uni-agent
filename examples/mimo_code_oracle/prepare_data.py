"""Convert MiMo Code parquet into Uni-Agent task configurations."""

import argparse
import json
from pathlib import Path

from datasets import Dataset, load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True, help="Original MiMo code.parquet")
    parser.add_argument("--image-map", required=True, help="MiMo image-mapping.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--instance-id", help="Optional task ID for a smoke test")
    args = parser.parse_args()

    with open(args.image_map, encoding="utf-8") as f:
        images = {item["dataset_image"]: item["dockerhub_image"] for item in map(json.loads, f)}
    dataset = load_dataset("parquet", data_files=args.data_path, split="train")
    rows = []
    for row in dataset:
        instance_json = row["extra_info"]["instance_json"]
        instance = json.loads(instance_json)
        instance_id = instance["instance_id"]
        if args.instance_id and instance_id != args.instance_id:
            continue
        image = images.get(instance["docker_image"])
        if not image:
            raise ValueError(f"{instance_id}: missing image mapping for {instance['docker_image']}")
        rows.append(
            {
                "data_source": row["data_source"],
                "prompt": row["prompt"],
                "extra_info": {
                    "tools_kwargs": {
                        "task": {
                            "name": "mimo_oracle",
                            "sandbox": {
                                "provider": "docker",
                                "image": image,
                                "sandbox_kwargs": {"run_args": ["--network", "none"]},
                            },
                            "metadata": {"instance_id": instance_id, "instance_json": instance_json},
                        }
                    }
                },
            }
        )
    if not rows:
        raise ValueError("No matching MiMo tasks")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows).to_parquet(str(output))
    print(f"Wrote {len(rows)} tasks to {output}")


if __name__ == "__main__":
    main()
