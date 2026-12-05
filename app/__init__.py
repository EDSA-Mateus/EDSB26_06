"""Customer retention decision support app.

Run it from the project root with:  python -m app

    settings.py   paths and business assumptions (cost, success rate, horizon)
    artifacts.py  loads the model and config saved by notebook 04
    scoring.py    reads and checks inputs, then scores them with src.decision
    campaign.py   who to contact within the budget, and what it is worth
    texts.py      Markdown texts shown to the user
    charts.py     decision-matrix charts
    workflows.py  what each tab does, from inputs to outputs
    ui.py         Gradio layout and buttons
"""
