.PHONY: setup run clean

setup:
	python3 -m venv venv
	. venv/bin/activate && pip install -r requirements.txt
	cp -n .env.example .env 2>/dev/null || true
	@echo ""
	@echo "Done. Add your OPENAI_API_KEY to .env, then run: make run"

run:
	. venv/bin/activate && uvicorn main:app --reload --port 8000

clean:
	rm -rf data/chroma uploads/*
	@echo "Cleared vector store and uploads."
