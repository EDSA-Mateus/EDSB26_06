"""Gradio interface: the layout of the three tabs and the buttons that call workflows.

No calculations here; this file only places components and passes values to app.workflows.
"""

from contextlib import contextmanager

import gradio as gr

from app import workflows
from app.scoring import InputError
from app.settings import DEFAULT_BUDGET


@contextmanager
def errors_as_messages():
    """Show input problems to the user as a Gradio error message instead of crashing."""
    try:
        yield
    except InputError as error:
        raise gr.Error(str(error)) from error


def build_ui(art):
    """Build the whole interface for the loaded artifacts (art)."""
    with gr.Blocks(title="Customer retention decision support") as demo:
        gr.Markdown(
            "# Customer retention decision support\n"
            "Enter the data of one customer (or upload a list) and the tool tells you **who to contact, in what order "
            "and how much you can expect to gain**."
        )
        with gr.Tab("Single customer"):
            customer_tab(art)
        with gr.Tab("Customer list"):
            list_tab(art)
        with gr.Tab("How to read the results"):
            gr.Markdown(workflows.about(art))
    return demo


def customer_tab(art):
    """One input per column the model needs, a button, and the recommendation."""
    fields = [input_field(col, art) for col in art.input_columns]
    button = gr.Button("Analyze customer", variant="primary")
    summary_box = gr.Markdown()
    plot = gr.Plot(label="Decision matrix")

    def analyze_customer(
        *values,
    ):  # the name is also the API endpoint: /analyze_customer
        with errors_as_messages():
            return workflows.analyze_customer(values, art)

    button.click(analyze_customer, inputs=fields, outputs=[summary_box, plot])


def list_tab(art):
    """CSV upload, contact budget, and the campaign results."""
    gr.Markdown(
        "The CSV needs these columns: "
        + ", ".join(art.input_columns)
        + ". Optional: `Customer ID`."
    )
    csv_input = gr.File(label="Customer CSV", file_types=[".csv"])
    budget_input = gr.Number(
        value=DEFAULT_BUDGET,
        precision=0,
        label="How many customers can the team contact?",
    )
    button = gr.Button("Analyze list", variant="primary")
    summary_box = gr.Markdown()
    plot = gr.Plot(label="Decision matrix")
    table_box = gr.Dataframe(label="Customers ranked by priority")
    download_box = gr.File(label="Download the list as CSV")

    def analyze_list(
        csv_file, budget
    ):  # the name is also the API endpoint: /analyze_list
        path = (
            None
            if csv_file is None
            else (csv_file if isinstance(csv_file, str) else csv_file.name)
        )
        with errors_as_messages():
            return workflows.analyze_list(path, budget, art)

    button.click(
        analyze_list,
        inputs=[csv_input, budget_input],
        outputs=[summary_box, plot, table_box, download_box],
    )


def input_field(col, art):
    """Dropdown for a categorical column, number box (with its training range) for a numeric one."""
    if col in art.choices:
        return gr.Dropdown(art.choices[col], value=art.defaults[col], label=col)
    low, high = art.ranges[col]
    return gr.Number(
        value=art.defaults[col],
        label=col,
        info=f"Range in the training set: {low:g} to {high:g}",
    )
