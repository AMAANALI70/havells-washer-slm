# Architecture diagrams (Excalidraw)

| Diagram | Scene (editable) | Rendered |
|---|---|---|
| Approach 2 end-to-end architecture | [`approach2_architecture.excalidraw`](approach2_architecture.excalidraw) | [`approach2_architecture.svg`](approach2_architecture.svg) |
| Execution safety gate decision order | [`safety_gate_flow.excalidraw`](safety_gate_flow.excalidraw) | [`safety_gate_flow.svg`](safety_gate_flow.svg) |
| ESP32-S3 N32R16V deployment + development path | [`esp32_deployment.excalidraw`](esp32_deployment.excalidraw) | [`esp32_deployment.svg`](esp32_deployment.svg) |
| Model internals: tokenizer → embeddings → encoder × 4 → attention → 39 heads → decoder | [`model_pipeline.excalidraw`](model_pipeline.excalidraw) | [`model_pipeline.svg`](model_pipeline.svg) |

- **Edit by hand:** open a `.excalidraw` file on [excalidraw.com](https://excalidraw.com) (File → Open), then save it back.
- **Edit as code:** change [`generate_diagrams.py`](generate_diagrams.py), then run `sh render_all.sh`. This needs Python 3, Node.js 22+ and a local Chrome, Edge or Firefox for [`@excalidraw/cli`](https://github.com/excalidraw/cli).
- The SVGs embed their font (Nunito), so they render the same on GitHub and offline.
- Update the numbers in the scenes together with `TIMELINE.md` whenever a new experiment replaces the current best model.
