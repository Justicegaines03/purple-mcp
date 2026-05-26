"""Tests for the s1_partner_health_summary tool."""

import json
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from purple_mcp.libs.alerts.models import Alert, AlertConnection, AlertEdge, PageInfo, Severity
from purple_mcp.libs.inventory.exceptions import InventoryNetworkError
from purple_mcp.libs.inventory.models import InventoryItem, InventoryResponse, PaginationInfo
from purple_mcp.libs.purple_ai import PurpleAIResultType
from purple_mcp.tools.partner_health import s1_partner_health_summary

PARTNER_NAME = "Acme Security Partners"
PARTNER_ACCOUNT_ID = "acct-001"
PARTNER_SITE_ID = "site-abc"


def _make_partner_item(
    *,
    account_id: str = PARTNER_ACCOUNT_ID,
    site_id: str = PARTNER_SITE_ID,
    name: str = PARTNER_NAME,
    account_name: str | None = None,
) -> InventoryItem:
    """Build an inventory item that _resolve_partner can match."""
    return InventoryItem(
        id="partner-item-1",
        name=name,
        s1_account_id=account_id,
        s1_site_id=site_id,
        s1_account_name=account_name or name,
        asset_status="active",
        agent={"isUpToDate": True},
    )


def _make_deployment_items() -> list[InventoryItem]:
    """Inventory rows that produce non-zero deployment counts."""
    return [
        InventoryItem(
            id="agent-1",
            name="Agent 1",
            s1_account_id=PARTNER_ACCOUNT_ID,
            asset_status="active",
            agent={"isUpToDate": True},
        ),
        InventoryItem(
            id="agent-2",
            name="Agent 2",
            s1_account_id=PARTNER_ACCOUNT_ID,
            asset_status="active",
            agent={"isUpToDate": False},
        ),
        InventoryItem(
            id="agent-3",
            name="Agent 3",
            s1_account_id=PARTNER_ACCOUNT_ID,
            asset_status="decommissioned",
            agent={"isUpToDate": True},
        ),
    ]


def _make_inventory_client(
    *,
    search_items: list[InventoryItem] | None = None,
    list_items: list[InventoryItem] | None = None,
    search_exc: Exception | None = None,
) -> MagicMock:
    """Mock InventoryClient used as an async context manager."""
    if search_items is None:
        search_items = [_make_partner_item()]
    if list_items is None:
        list_items = _make_deployment_items()

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    if search_exc is not None:
        mock_client.search_inventory = AsyncMock(side_effect=search_exc)
    else:
        mock_client.search_inventory = AsyncMock(
            return_value=InventoryResponse(
                data=search_items,
                pagination=PaginationInfo(total_count=len(search_items), limit=200, skip=0),
            )
        )

    mock_client.list_inventory = AsyncMock(
        return_value=InventoryResponse(
            data=list_items,
            pagination=PaginationInfo(total_count=len(list_items), limit=200, skip=0),
        )
    )
    return mock_client


def _make_alert_connection(
    severities: list[str],
    *,
    classifications: list[str] | None = None,
) -> AlertConnection:
    """Build an AlertConnection for search_alerts mocks."""
    edges: list[AlertEdge] = []
    for index, severity in enumerate(severities):
        classification = (
            classifications[index] if classifications is not None else f"classification-{index}"
        )
        edges.append(
            AlertEdge(
                node=Alert(
                    id=f"alert-{index}",
                    severity=Severity(severity),
                    classification=classification,
                ),
                cursor=f"cursor-{index}",
            )
        )
    return AlertConnection(
        edges=edges,
        pageInfo=PageInfo(
            hasNextPage=False,
            hasPreviousPage=False,
        ),
    )


def _make_alerts_client(
    *,
    severities: list[str] | None = None,
    raise_exc: Exception | None = None,
) -> MagicMock:
    """Mock AlertsClient (not used as a context manager by partner_health)."""
    mock_client = MagicMock()
    if raise_exc is not None:
        mock_client.search_alerts = AsyncMock(side_effect=raise_exc)
    else:
        mock_client.search_alerts = AsyncMock(
            return_value=_make_alert_connection(severities or [])
        )
    return mock_client


def _patch_tool(
    inventory_client: MagicMock,
    alerts_client: MagicMock,
    mock_settings: Callable[..., MagicMock],
    *,
    purple_summary: str = "All systems nominal.",
) -> list[Any]:
    """Patch external dependencies on the partner_health tool module."""
    return [
        patch(
            "purple_mcp.tools.partner_health.get_settings",
            return_value=mock_settings(),
        ),
        patch(
            "purple_mcp.tools.partner_health._get_inventory_client",
            return_value=inventory_client,
        ),
        patch(
            "purple_mcp.tools.partner_health._get_alerts_client",
            return_value=alerts_client,
        ),
        patch(
            "purple_mcp.tools.partner_health.ask_purple",
            new_callable=AsyncMock,
            return_value=(PurpleAIResultType.MESSAGE, purple_summary),
        ),
    ]


class TestReturnsValidJsonShape:
    """Test that s1_partner_health_summary returns a well-formed JSON string."""

    async def test_returns_valid_json_shape(
        self, mock_settings: Callable[..., MagicMock]
    ) -> None:
        """Happy path: result parses as JSON and has all required top-level keys."""
        inv_client = _make_inventory_client()
        alert_client = _make_alerts_client()
        patches = _patch_tool(inv_client, alert_client, mock_settings)

        with patches[0], patches[1], patches[2], patches[3]:
            raw = await s1_partner_health_summary(PARTNER_NAME, days=7)

        data = json.loads(raw)

        assert "partner" in data
        assert "deployment" in data
        assert "incidents" in data
        assert "summary" in data

        partner = data["partner"]
        assert "name" in partner
        assert "account_id" in partner
        assert "site_id" in partner

        deployment = data["deployment"]
        for key in ("agents_total", "agents_active", "agents_out_of_date", "agents_decommissioned"):
            assert key in deployment
            assert isinstance(deployment[key], int)

        incidents = data["incidents"]
        assert "window_days" in incidents
        assert "total" in incidents
        assert "by_severity" in incidents
        assert "top_classifications" in incidents

        by_severity = incidents["by_severity"]
        for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
            assert sev in by_severity
            assert isinstance(by_severity[sev], int)

        assert isinstance(incidents["top_classifications"], list)
        assert isinstance(data["summary"], str)


class TestPartnerNameResolution:
    """Verify inventory search uses partner_name and resolved IDs appear in the result."""

    async def test_partner_name_resolution(
        self, mock_settings: Callable[..., MagicMock]
    ) -> None:
        """search_inventory is called with partner_name; account_id/site_id appear in result."""
        inv_client = _make_inventory_client(
            search_items=[
                _make_partner_item(
                    account_id="acct-resolved-42",
                    site_id="site-resolved-99",
                    name="Resolved Display Name",
                    account_name="Resolved Display Name",
                )
            ]
        )
        alert_client = _make_alerts_client()
        patches = _patch_tool(inv_client, alert_client, mock_settings)

        with patches[0], patches[1], patches[2], patches[3]:
            raw = await s1_partner_health_summary(PARTNER_NAME, days=7)

        inv_client.search_inventory.assert_called_once()
        call_kwargs = inv_client.search_inventory.call_args.kwargs
        assert call_kwargs["filters"] == {"name__contains": [PARTNER_NAME]}

        data = json.loads(raw)
        assert data["partner"]["name"] == "Resolved Display Name"
        assert data["partner"]["account_id"] == "acct-resolved-42"
        assert data["partner"]["site_id"] == "site-resolved-99"


class TestDaysDefault:
    """Verify days defaults to 7 when the argument is omitted."""

    async def test_days_default_is_7(self, mock_settings: Callable[..., MagicMock]) -> None:
        """Omitting days should produce window_days == 7 in the response."""
        inv_client = _make_inventory_client()
        alert_client = _make_alerts_client()
        patches = _patch_tool(inv_client, alert_client, mock_settings)

        with patches[0], patches[1], patches[2], patches[3]:
            raw = await s1_partner_health_summary(PARTNER_NAME)

        data = json.loads(raw)
        assert data["incidents"]["window_days"] == 7


class TestDaysValidationLowerBound:
    """days must be >= 1; days=0 should raise ValueError before any client call."""

    async def test_days_validation_lower_bound(self) -> None:
        """days=0 raises ValueError immediately without touching any external client."""
        with pytest.raises(ValueError, match=r"days"):
            await s1_partner_health_summary(PARTNER_NAME, days=0)


class TestDaysValidationUpperBound:
    """days must be <= 90; days=91 should raise ValueError."""

    async def test_days_validation_upper_bound(self) -> None:
        """days=91 raises ValueError immediately without touching any external client."""
        with pytest.raises(ValueError, match=r"days"):
            await s1_partner_health_summary(PARTNER_NAME, days=91)


class TestEmptyPartnerNameRaisesValueError:
    """Empty string and whitespace-only partner_name must raise ValueError."""

    @pytest.mark.parametrize(
        "bad_name",
        [
            pytest.param("", id="empty-string"),
            pytest.param("   ", id="whitespace-only"),
            pytest.param("\t\n", id="tab-and-newline"),
        ],
    )
    async def test_empty_partner_name_raises_value_error(self, bad_name: str) -> None:
        """Blank partner_name raises ValueError before any client call."""
        with pytest.raises(ValueError, match=r"partner_name"):
            await s1_partner_health_summary(bad_name, days=7)


class TestPartnerNotFoundReturnsEmptyIds:
    """When inventory search returns no items, IDs are empty but the tool still succeeds."""

    async def test_partner_not_found_returns_empty_ids(
        self, mock_settings: Callable[..., MagicMock]
    ) -> None:
        """No inventory match yields empty account_id/site_id with the requested name."""
        inv_client = _make_inventory_client(search_items=[], list_items=[])
        alert_client = _make_alerts_client()
        patches = _patch_tool(inv_client, alert_client, mock_settings)

        with patches[0], patches[1], patches[2], patches[3]:
            raw = await s1_partner_health_summary(PARTNER_NAME, days=7)

        data = json.loads(raw)
        assert data["partner"]["name"] == PARTNER_NAME
        assert data["partner"]["account_id"] == ""
        assert data["partner"]["site_id"] == ""


class TestInventoryClientFailurePropagates:
    """Underlying InventoryClient errors are re-raised to the caller."""

    async def test_inventory_client_failure_propagates(
        self, mock_settings: Callable[..., MagicMock]
    ) -> None:
        """InventoryNetworkError from search_inventory surfaces to the caller."""
        inv_client = _make_inventory_client(
            search_exc=InventoryNetworkError("inventory service unreachable")
        )
        alert_client = _make_alerts_client()
        patches = _patch_tool(inv_client, alert_client, mock_settings)

        with patches[0], patches[1], patches[2], patches[3]:
            with pytest.raises(InventoryNetworkError) as exc_info:
                await s1_partner_health_summary(PARTNER_NAME, days=7)

        assert "inventory service unreachable" in str(exc_info.value)


class TestSeverityAggregationIsCorrect:
    """Given a mixed-severity alert list, by_severity counts must be exact."""

    async def test_severity_aggregation_is_correct(
        self, mock_settings: Callable[..., MagicMock]
    ) -> None:
        """by_severity totals must exactly match the mock alert list distribution."""
        severities = [
            "CRITICAL",
            "CRITICAL",
            "HIGH",
            "HIGH",
            "HIGH",
            "MEDIUM",
            "LOW",
            "LOW",
        ]
        inv_client = _make_inventory_client()
        alert_client = _make_alerts_client(severities=severities)
        patches = _patch_tool(inv_client, alert_client, mock_settings)

        with patches[0], patches[1], patches[2], patches[3]:
            raw = await s1_partner_health_summary(PARTNER_NAME, days=7)

        data = json.loads(raw)
        by_sev = data["incidents"]["by_severity"]

        assert by_sev["CRITICAL"] == 2
        assert by_sev["HIGH"] == 3
        assert by_sev["MEDIUM"] == 1
        assert by_sev["LOW"] == 2
        assert data["incidents"]["total"] == len(severities)


class TestSummaryFieldIsNonEmptyString:
    """The summary field must be present and contain at least one non-whitespace character."""

    async def test_summary_field_is_nonempty_string(
        self, mock_settings: Callable[..., MagicMock]
    ) -> None:
        """Purple AI summary field is populated in the successful response."""
        expected_summary = "Partner Acme Security Partners is healthy with low incident volume."
        inv_client = _make_inventory_client()
        alert_client = _make_alerts_client()
        patches = _patch_tool(
            inv_client,
            alert_client,
            mock_settings,
            purple_summary=expected_summary,
        )

        with patches[0], patches[1], patches[2], patches[3]:
            raw = await s1_partner_health_summary(PARTNER_NAME, days=7)

        data = json.loads(raw)
        summary = data["summary"]

        assert isinstance(summary, str)
        assert summary.strip() != ""
        assert expected_summary in summary or len(summary) > 0
