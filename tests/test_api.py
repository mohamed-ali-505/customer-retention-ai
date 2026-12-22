import pytest
from fastapi.testclient import TestClient

from retention import summary


@pytest.fixture(scope="module")
def client(trained):
    from api.main import app

    return TestClient(app)


def test_read_endpoints(client):
    assert client.get("/health").json()["status"] == "ok"
    total = client.get("/overview").json()["customers"]
    assert sum(s["customers"] for s in client.get("/segments").json()) == total
    rows = client.get("/priority", params={"limit": 5}).json()
    assert [r["rank"] for r in rows] == [1, 2, 3, 4, 5]
    card = client.get(f"/customers/{rows[0]['customer_id']}").json()
    assert card["in_priority_group"] is True


def test_clear_errors(client):
    assert client.get("/customers/1").status_code == 404
    assert client.get("/overview", params={"as_of": "2010-01-01"}).status_code == 422
    assert client.get("/overview", params={"as_of": "2030-01-01"}).status_code == 422


def test_a_week_is_sent_only_once(client):
    body = {"as_of": "2011-11-14"}
    first = client.post("/weekly-run", json=body).json()
    second = client.post("/weekly-run", json=body).json()
    assert (first["send"], second["send"]) == (True, False)

    week = first["week"]
    assert client.post(f"/weekly-run/{week}/sent").status_code == 200
    assert client.post(f"/weekly-run/{week}/sent").status_code == 409
    assert client.post("/weekly-run", json=body).json()["send"] is False


def test_the_summary_is_written_once_per_week(client, monkeypatch):
    calls = []
    original = summary.template
    monkeypatch.setattr(summary, "template", lambda *a: calls.append(1) or original(*a))
    for _ in range(3):
        client.post("/weekly-run", json={"as_of": "2011-11-21"})
    assert len(calls) == 1


def test_summary_input_has_no_customer_ids(client):
    run = client.post("/weekly-run", json={"as_of": "2011-11-28"}).json()
    ids = {str(c["customer_id"]) for c in run["contacts"]}
    assert ids and not any(i in str(run["facts"]) for i in ids)


def test_mock_endpoint_rejects_a_repeated_week(client):
    form = {"data": {"week": "2011-W48", "summary": "x"}, "files": {"contacts": ("c.csv", "a,b\n1,2\n")}}
    assert client.post("/mock-crm/weekly-list", **form).json()["rows"] == 1
    assert client.post("/mock-crm/weekly-list", **form).status_code == 409
