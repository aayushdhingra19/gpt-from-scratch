import json

import pytest

from gpt import plot


@pytest.fixture
def figures(monkeypatch):
    """Collects each figure instead of writing it, so its contents can be checked."""
    drawn = []
    monkeypatch.setattr(plot, "save", lambda figure, path: drawn.append(figure.axes[0]))
    return drawn


def lines(axes):
    return {line.get_label(): list(line.get_ydata()) for line in axes.lines}


def write_run(folder, evaluated_step=20):
    history = [
        {"step": 0, "train_loss": 4.0, "val_loss": 4.1},
        {"step": 10, "train_loss": 2.0, "val_loss": 2.5},
        {"step": 20, "train_loss": 1.0, "val_loss": 3.0},
    ]
    (folder / "metrics.json").write_text(json.dumps({"history": history}))
    context = {"training": {"loss": [6, 5, 4, 2, 1, 1]}, "validation": {"loss": [7, 6, 5, 3, 2, 4]}}
    evaluation = {"final": {"step": evaluated_step}, "best": {"loss_by_context_length": context}}
    (folder / "evaluation.json").write_text(json.dumps(evaluation))


def test_loss_figure_shows_the_saved_history(tmp_path, figures):
    write_run(tmp_path)
    plot.plot_loss(tmp_path)
    assert lines(figures[0])["training"] == [4.0, 2.0, 1.0]
    assert lines(figures[0])["validation"] == [4.1, 2.5, 3.0]
    assert "best: 2.500 at step 10" in [t.get_text() for t in figures[0].texts]


def test_context_figure_averages_doubling_ranges_and_keeps_the_rest(tmp_path, figures):
    write_run(tmp_path)
    plot.plot_context(tmp_path)
    assert lines(figures[0])["training text"] == [6, 5, 3, 1]
    assert lines(figures[0])["validation text"] == [7, 6, 4, 3]
    assert [t.get_text() for t in figures[0].get_xticklabels()] == ["1", "2", "3-4", "5-6"]


def test_context_figure_refuses_an_outdated_evaluation(tmp_path, figures):
    write_run(tmp_path, evaluated_step=10)
    with pytest.raises(ValueError, match="gpt.evaluate"):
        plot.plot_context(tmp_path)
