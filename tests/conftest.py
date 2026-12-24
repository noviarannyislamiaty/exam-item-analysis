import pytest

from itemanalysis.data import generate_exam
from itemanalysis.pipeline import analyze


@pytest.fixture(scope="session")
def exam():
    return generate_exam(n_students=800, n_items=30, seed=7)


@pytest.fixture(scope="session")
def result(exam):
    return analyze(exam.responses, exam.key)
