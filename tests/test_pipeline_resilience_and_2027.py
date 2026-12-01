"""Tests for pipeline resilience (API outages, fallbacks) and year-2027 readiness."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from config.settings import WEATHER_LOCATIONS
from src.database.db_manager import get_engine, init_db
from src.evaluation.backtest import Backtester
from src.ingestion.energy_charts_client import EnergyChartsClient
from src.ingestion.entsoe_client import ENTSOEClient
from src.ingestion.ote_client import OTEClient
from src.ingestion.weather_client import WeatherClient
from src.models.predict import PricePredictor
from src.models.train import ModelTrainer
from src.transformation.feature_engineering import FeatureEngineer


class TestWeatherResilience:
    """WeatherClient must survive partial and total Open-Meteo outages."""

    def test_fetch_all_locations_survives_partial_failure(self) -> None:
        client = WeatherClient()
        good_df = client._generate_synthetic_weather(
            WEATHER_LOCATIONS[0], date(2026, 11, 1), date(2026, 11, 3), is_forecast=False
        )

        def fake_fetch(loc, start, end):
            if loc["name"] == "Praha":
                raise requests.HTTPError("timeout for Praha")
            df = good_df.copy()
            df["location_name"] = loc["name"]
            return df

        with patch.object(client, "fetch_historical", side_effect=fake_fetch):
            result = client.fetch_all_locations(WEATHER_LOCATIONS, date(2026, 11, 1), date(2026, 11, 3))

        assert not result.empty
        assert "Praha" not in set(result["location_name"])
        assert set(result["location_name"]) == {"Brno", "Ostrava", "Plzeň"}

    def test_fetch_all_locations_falls_back_to_synthetic_on_total_outage(self) -> None:
        client = WeatherClient()
        with (
            patch.object(client, "fetch_historical", side_effect=requests.Timeout("Open-Meteo down")),
            patch("time.sleep", return_value=None),
        ):
            result = client.fetch_all_locations(
                WEATHER_LOCATIONS,
                date.today() - timedelta(days=10),
                date.today() - timedelta(days=5),
            )

        assert not result.empty
        assert set(result["location_name"]) == {loc["name"] for loc in WEATHER_LOCATIONS}
        assert not result["is_forecast"].any()

    def test_fetch_forecast_all_locations_falls_back_on_total_outage(self) -> None:
        client = WeatherClient()
        with (
            patch.object(client, "fetch_forecast", side_effect=requests.Timeout("Open-Meteo down")),
            patch("time.sleep", return_value=None),
        ):
            result = client.fetch_forecast_all_locations(WEATHER_LOCATIONS, days_ahead=3)

        assert not result.empty
        assert result["is_forecast"].all()
        assert len(result) == len(WEATHER_LOCATIONS) * 72

    def test_weather_429_respects_retry_after(self) -> None:
        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.headers = {"Retry-After": "1"}

        resp_ok = MagicMock()
        resp_ok.status_code = 200
        resp_ok.raise_for_status.return_value = None
        resp_ok.json.return_value = {
            "hourly": {
                "time": ["2027-01-01T00:00", "2027-01-01T01:00"],
                "temperature_2m": [1.0, 0.5],
                "cloudcover": [50, 60],
                "windspeed_10m": [4.0, 4.2],
                "direct_normal_irradiance": [0.0, 0.0],
            }
        }

        session = MagicMock()
        session.headers = {}
        session.get.side_effect = [resp_429, resp_ok]

        client = WeatherClient(session=session)
        with patch("time.sleep", return_value=None):
            df = client.fetch_forecast(WEATHER_LOCATIONS[0], days_ahead=1)

        assert len(df) == 2
        assert session.get.call_count == 2


class TestEnergyChartsAndOTEResilience:
    """Energy-Charts and OTE clients must handle malformed payloads and retries."""

    def test_energy_charts_error_json_returns_empty(self) -> None:
        df = EnergyChartsClient._parse({"error": "rate limit exceeded"})
        assert df.empty

    def test_ote_json_retries_before_html_fallback(self) -> None:
        payload = {
            "data": {
                "dataLine": [
                    {
                        "title": "60min cena (EUR/MWh)",
                        "type": "1",
                        "point": [{"x": str(i + 1), "y": 80.0 + i} for i in range(24)],
                    }
                ]
            }
        }
        ok_resp = MagicMock()
        ok_resp.raise_for_status.return_value = None
        ok_resp.json.return_value = payload

        session = MagicMock()
        session.headers = {}
        session.get.side_effect = [requests.Timeout("transient"), ok_resp]

        client = OTEClient(session=session)
        with patch("time.sleep", return_value=None):
            records = client.fetch_day_ahead_prices(date(2027, 1, 15))

        assert len(records) == 24
        assert records[0]["market_type"] == "day_ahead"
        assert session.get.call_count == 2


class TestYear2027Readiness:
    """Verify DST transitions, Czech holidays, and end-to-end pipeline in 2027."""

    def test_ote_2027_dst_days_have_unique_timestamps(self) -> None:
        client = OTEClient()
        # 2027 spring forward (2027-03-28) and autumn fall-back (2027-10-31)
        for dst_day in (date(2027, 3, 28), date(2027, 10, 31)):
            recs = client._generate_synthetic_prices(dst_day)
            ts_list = [r["timestamp_utc"] for r in recs]
            assert len(ts_list) == 24
            assert len(set(ts_list)) == 24, f"Duplicate UTC timestamps on {dst_day}"

    def test_ote_json_2027_dst_days(self) -> None:
        def _client_with(n_points: int) -> OTEClient:
            session = MagicMock()
            session.headers = {}
            session.get.return_value.raise_for_status.return_value = None
            session.get.return_value.json.return_value = {
                "data": {
                    "dataLine": [
                        {
                            "title": "15min cena (EUR/MWh)",
                            "type": "1",
                            "point": [{"x": str(i + 1), "y": 90.0} for i in range(n_points)],
                        }
                    ]
                }
            }
            return OTEClient(session=session)

        assert len(_client_with(92)._fetch_json_prices(date(2027, 3, 28))) == 23
        assert len(_client_with(100)._fetch_json_prices(date(2027, 10, 31))) == 25

    def test_czech_holidays_2026_to_2027_boundary_and_2027_dates(self) -> None:
        fe = FeatureEngineer()
        timestamps = pd.DatetimeIndex(
            [
                pd.Timestamp("2026-12-31 22:00:00", tz="UTC"),  # 2026-12-31 23:00 CET (not holiday)
                pd.Timestamp("2026-12-31 23:00:00", tz="UTC"),  # 2027-01-01 00:00 CET (New Year 2027!)
                pd.Timestamp("2027-01-01 23:00:00", tz="UTC"),  # 2027-01-02 00:00 CET (not holiday)
                pd.Timestamp("2027-03-26 12:00:00", tz="UTC"),  # Good Friday 2027
                pd.Timestamp("2027-03-29 12:00:00", tz="UTC"),  # Easter Monday 2027
                pd.Timestamp("2027-12-25 12:00:00", tz="UTC"),  # Christmas Day 2027
            ]
        )
        df = pd.DataFrame(index=timestamps)
        result = fe._add_holiday_flag(df)
        assert result["is_holiday"].tolist() == [False, True, False, True, True, True]

    def test_feature_engineer_falls_back_to_synthetic_prices_and_handles_dups(self) -> None:
        engine = get_engine("sqlite:///:memory:")
        init_db(engine)

        ote = OTEClient()
        wc = WeatherClient()
        ec = ENTSOEClient(api_token="")

        start, end = date(2026, 12, 20), date(2027, 1, 10)
        price_rows = []
        d = start
        while d <= end:
            price_rows.extend(ote._generate_synthetic_prices(d))
            d += timedelta(days=1)
        ote.save_to_db(pd.DataFrame(price_rows), engine)

        weather_df = pd.concat(
            [wc._generate_synthetic_weather(loc, start, end, is_forecast=False) for loc in WEATHER_LOCATIONS],
            ignore_index=True,
        )
        wc.save_to_db(weather_df, engine)
        ec.save_to_db(ec._generate_synthetic_generation(start, end), engine)

        fe = FeatureEngineer()
        ft = fe.build_feature_table(engine)
        assert not ft.empty
        assert ft.index.min().year == 2026
        assert ft.index.max().year == 2027
        fe.save_to_db(ft, engine)

        # Inference features must handle duplicate timestamps and gaps gracefully
        fc_df = wc._generate_synthetic_weather(
            WEATHER_LOCATIONS[0], date(2027, 1, 11), date(2027, 1, 12), is_forecast=True
        )
        dup_prices = pd.DataFrame(price_rows[-200:] + price_rows[-5:])
        inf = fe.build_inference_features(fc_df, dup_prices)
        assert len(inf) == 48
        assert inf["price_lag_24h"].notna().any()

    def test_end_to_end_pipeline_across_2026_2027_boundary(self, tmp_path: Path) -> None:
        engine = get_engine("sqlite:///:memory:")
        init_db(engine)

        ote = OTEClient()
        wc = WeatherClient()
        ec = ENTSOEClient(api_token="")

        start, end = date(2026, 12, 15), date(2027, 1, 15)
        price_rows = []
        d = start
        while d <= end:
            for rec in ote._generate_synthetic_prices(d):
                rec["market_type"] = "day_ahead"
                price_rows.append(rec)
            d += timedelta(days=1)
        ote.save_to_db(pd.DataFrame(price_rows), engine)

        weather_df = wc._generate_synthetic_weather(WEATHER_LOCATIONS[0], start, end, is_forecast=False)
        wc.save_to_db(weather_df, engine)
        ec.save_to_db(ec._generate_synthetic_generation(start, end), engine)

        fe = FeatureEngineer()
        ft = fe.build_feature_table(engine)
        fe.save_to_db(ft, engine)

        model_path = tmp_path / "model_2027.joblib"
        trainer = ModelTrainer(model_path=model_path, model_version="1.0.0")
        metrics = trainer.run(engine)
        assert metrics["cv_mean_mae"] >= 0
        assert model_path.exists()

        fc_df = wc._generate_synthetic_weather(
            WEATHER_LOCATIONS[0], date(2027, 1, 16), date(2027, 1, 17), is_forecast=True
        )
        predictor = PricePredictor(model_path=model_path, model_version="1.0.0")
        preds = predictor.run(engine, fc_df, pd.DataFrame(price_rows[-200:]))
        assert len(preds) == 24

        # Backtester date-filtered query (PostgreSQL-safe target_timestamp_utc)
        bt = Backtester(engine=engine, model_version="1.0.0")
        actuals_df, preds_df = bt.load_data(start_date=date(2027, 1, 1), end_date=date(2027, 1, 20))
        assert not actuals_df.empty
        assert not preds_df.empty
