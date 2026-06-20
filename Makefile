.PHONY: setup demo smoke test train detect

setup:
	pip install -r requirements.txt

demo:            ## regenerate the synthetic-data showcase images into out/
	python scripts/demo_data.py

smoke:           ## end-to-end plumbing check (generator -> labels -> grouping -> model -> train step -> infer)
	python scripts/smoke_test.py

test:
	python -m pytest -q

train:           ## stage 1: dense heads on infinite synthetic data
	python -m guidet.train --steps 3000 --batch 8 --width 1024 --height 640

detect:          ## IMG=path/to/screenshot.png make detect
	python -m guidet.infer --image $(IMG) --ckpt runs/dense.pt --out out/detections.png
