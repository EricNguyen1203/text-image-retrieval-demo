from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_project_path
from src.milvus_client import connect_milvus
from src.search_engine import SearchEngine


config = load_config()
connect_milvus(host=config["milvus"]["host"], port=config["milvus"]["port"])
engine = SearchEngine(config)
configured_image_dir = resolve_project_path(config["data"]["image_dir"])


def resolve_image_for_gradio(stored_image_path: str) -> Path:
    """Map stored Kaggle paths back to local image files when possible."""
    stored_path = Path(stored_image_path)
    local_by_name = configured_image_dir / stored_path.name
    if local_by_name.exists():
        return local_by_name

    project_path = resolve_project_path(stored_image_path)
    if project_path.exists():
        return project_path

    return stored_path


def run_search(query: str, top_k: int):
    """Return gallery items and a compact table for Gradio."""
    results = engine.search_by_text(query, top_k=top_k)
    gallery_items = []
    table_rows = []

    for item in results:
        image_path = resolve_image_for_gradio(item["image_path"])
        gallery_items.append((str(image_path), f'{item["rank"]}. score={item["score"]:.4f}'))
        table_rows.append(
            [
                item["rank"],
                f'{item["score"]:.4f}',
                item["image_path"],
                item["caption"],
            ]
        )

    return gallery_items, table_rows


with gr.Blocks(title="Text-Image Retrieval Demo") as demo:
    gr.Markdown("# Text-Image Retrieval Demo")

    with gr.Row():
        query_input = gr.Textbox(
            label="Text query",
            value="a dog running on the grass",
            lines=2,
        )
        top_k_slider = gr.Slider(
            label="Top K",
            minimum=1,
            maximum=20,
            value=config["search"].get("top_k", 5),
            step=1,
        )

    search_button = gr.Button("Search", variant="primary")
    gallery = gr.Gallery(label="Retrieved images", columns=5, height=420)
    result_table = gr.Dataframe(
        headers=["rank", "score", "image_path", "caption"],
        label="Result details",
        wrap=True,
    )

    search_button.click(
        fn=run_search,
        inputs=[query_input, top_k_slider],
        outputs=[gallery, result_table],
    )


if __name__ == "__main__":
    allowed_paths = [str(configured_image_dir)] if configured_image_dir.exists() else None
    demo.launch(allowed_paths=allowed_paths)
