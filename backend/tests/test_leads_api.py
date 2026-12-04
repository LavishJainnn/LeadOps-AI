from uuid import uuid4

from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_swagger_and_openapi_available(client: TestClient) -> None:
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    paths = openapi_resp.json()["paths"]
    assert "/api/v1/health" in paths
    assert "/api/v1/leads" in paths
    assert "/api/v1/leads/{lead_id}" in paths

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200


def test_lead_crud_lifecycle(client: TestClient) -> None:
    # Create lead
    create_resp = client.post(
        "/api/v1/leads",
        json={
            "name": "  Aarav Mehta ",
            "email": "Aarav@Example.COM",
            "phone": "+919876543210",
            "company": "Acme Tech",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    lead_id = created["id"]
    assert created["name"] == "Aarav Mehta"
    assert created["email"] == "aarav@example.com"
    assert created["phone"] == "+919876543210"
    assert created["company"] == "Acme Tech"
    assert created["status"] == "new"

    # List leads with pagination and search
    list_resp = client.get("/api/v1/leads?limit=10&offset=0&status=new&q=aarav")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["total"] >= 1
    assert any(item["id"] == lead_id for item in list_data["items"])

    # Get lead detail
    detail_resp = client.get(f"/api/v1/leads/{lead_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["id"] == lead_id
    assert detail["events"] == []
    assert detail["latest_drafts"] == []

    # Update lead
    patch_resp = client.patch(
        f"/api/v1/leads/{lead_id}",
        json={"status": "review", "company": "Acme AI Labs"},
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["status"] == "review"
    assert updated["company"] == "Acme AI Labs"
    assert updated["email"] == "aarav@example.com"

    # Delete lead
    delete_resp = client.delete(f"/api/v1/leads/{lead_id}")
    assert delete_resp.status_code == 204

    # Verify deleted
    missing_resp = client.get(f"/api/v1/leads/{lead_id}")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["detail"]["code"] == "LEAD_NOT_FOUND"


def test_lead_duplicate_email_and_phone_return_409(client: TestClient) -> None:
    first = client.post(
        "/api/v1/leads",
        json={
            "name": "First Lead",
            "email": "dup@example.com",
            "phone": "+919811112222",
        },
    )
    assert first.status_code == 201

    dup_email = client.post(
        "/api/v1/leads",
        json={"name": "Second Lead", "email": "DUP@example.com"},
    )
    assert dup_email.status_code == 409
    assert dup_email.json()["detail"]["code"] == "LEAD_EMAIL_CONFLICT"

    dup_phone = client.post(
        "/api/v1/leads",
        json={"name": "Third Lead", "phone": "+919811112222"},
    )
    assert dup_phone.status_code == 409
    assert dup_phone.json()["detail"]["code"] == "LEAD_PHONE_CONFLICT"


def test_lead_validation_and_not_found_errors(client: TestClient) -> None:
    bad_phone = client.post("/api/v1/leads", json={"phone": "12345"})
    assert bad_phone.status_code == 422

    bad_status = client.post("/api/v1/leads", json={"status": "converted"})
    assert bad_status.status_code == 422

    missing_id = uuid4()
    assert client.get(f"/api/v1/leads/{missing_id}").status_code == 404
    assert client.patch(f"/api/v1/leads/{missing_id}", json={"name": "X"}).status_code == 404
    assert client.delete(f"/api/v1/leads/{missing_id}").status_code == 404
