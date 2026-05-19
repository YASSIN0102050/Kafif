# Contributing to Smart Basira

Thank you for helping improve Smart Basira — an assistive educational system for blind and low-vision learners.

## Getting Started

1. Fork the repository and clone your fork.
2. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e ".[dev]"
cp env.example .env
```

3. Run the interactive demo to verify setup:

```bash
python demo.py
```

## Development Workflow

- Keep changes focused and backward-compatible where possible.
- Match existing code style (type hints, docstrings for non-obvious logic).
- Add or update tests in `tests/` for new behavior.
- Never commit `.env` files or API keys.

## Running Tests

```bash
pytest
```

## Pull Requests

1. Create a feature branch from `main`.
2. Ensure tests pass locally.
3. Describe what changed and why in the PR body.
4. Include a short test plan for reviewers.

## Areas We Welcome Help

- Arabic TTS quality and offline fallbacks
- Auditory Syntax Tree sonification improvements
- Cognitive load model calibration
- Accessibility (screen reader, keyboard navigation)
- Edge deployment on Raspberry Pi

## Code of Conduct

Be respectful and inclusive. This project serves learners who depend on reliable, accessible tooling.
