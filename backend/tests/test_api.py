"""The API end to end: catalog, templates, analysis and projects."""

from fastapi.testclient import TestClient

from brickagents.server import app

client = TestClient(app)


def test_catalog_and_templates():
    assert client.get("/api/system").json()["name"] == "Brick Agents"
    kinds = client.get("/api/catalog").json()["kinds"]
    assert kinds[0]["type"] == "Task"
    ts = client.get("/api/templates").json()
    assert [t["id"] for t in ts] == ["bookshop", "weather", "specialist", "pricing"]
    assert all(t["recorded"] for t in ts)
    rec = client.get("/api/templates/pricing/recordings").json()
    assert rec[0]["runs"][0]["events"][0]["type"] == "run_started"
    assert client.get("/api/templates/nope/recordings").status_code == 404


def test_analyze():
    t = client.get("/api/templates").json()[0]
    a = client.post("/api/analyze", json=t["graph"]).json()
    assert a["ok"] and a["issues"] == []
    a = client.post("/api/analyze", json={"nodes": [], "edges": []}).json()
    assert not a["ok"] and "Add a Task" in a["issues"][0]


def test_projects_round_trip():
    p = client.post("/api/projects", json={"template": "weather"}).json()
    assert p["name"] == "Only what it's sent" and p["template"] == "weather"
    g = p["graph"]
    g["nodes"][0]["params"]["task"] = "Is it beach weather in Porto?"
    saved = client.put(f"/api/projects/{p['id']}", json={"name": "zz test project", "graph": g, "template": "x"}).json()
    assert saved["template"] == "weather"   # the template it came from can't be changed
    got = client.get(f"/api/projects/{p['id']}").json()
    assert got["name"] == "zz test project" and got["graph"]["nodes"][0]["params"]["task"].startswith("Is it")
    assert any(x["id"] == p["id"] for x in client.get("/api/projects").json())
    client.delete(f"/api/projects/{p['id']}")
    assert client.get(f"/api/projects/{p['id']}").status_code == 404
    assert client.get("/api/projects/..%2Fsecret").status_code == 404
