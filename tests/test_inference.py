import math
import unittest
from serving.inference import FraudScoringService
from serving.schemas import TransactionRequest


def _sample_req(**overrides) -> TransactionRequest:
    base = {
        "transaction_id": "TX_INF_001",
        "timestamp": "2026-02-01T02:15:00Z",
        "amount": 1850.0,
        "currency": "USD",
        "merchant_category": "ELECTRONICS",
        "entry_mode": "ECOMMERCE",
        "card_type": "PREPAID",
        "is_international": 1,
        "customer_age_days": 12.0,
        "tx_count_1h": 5,
        "tx_count_24h": 11,
        "avg_amount_30d": 65.0,
        "distance_from_home_km": 4200.0,
        "device_trust_score": 0.15,
        "ip_risk_score": 0.88,
    }
    base.update(overrides)
    return TransactionRequest(**base)


class TestInferenceIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = FraudScoringService()

    def test_health_ready(self):
        h = self.service.health_status()
        self.assertEqual(h["status"], "healthy")
        self.assertTrue(h["model_loaded"])

    def test_edge_case_missing_and_unseen_category_and_extreme_outlier(self):
        req = _sample_req(
            amount=950_000.0,
            merchant_category="UNSEEN_NFT_BROKER",
            device_trust_score=None,
            distance_from_home_km=None,
        )
        resp = self.service.predict_single(req)
        self.assertTrue(0.0 <= resp.fraud_probability <= 1.0)
        self.assertTrue(math.isfinite(resp.fraud_probability))
        self.assertFalse(resp.fallback_used)

    def test_fallback_engages_when_artifact_missing(self):
        degraded_svc = FraudScoringService(artifact_path="artifacts/missing_artifact.joblib")
        self.assertEqual(degraded_svc.health_status()["status"], "degraded")
        resp = degraded_svc.predict_single(_sample_req())
        self.assertTrue(resp.fallback_used)
        self.assertEqual(resp.model_version, "heuristic_fallback_v1")
        self.assertTrue(0.0 <= resp.fraud_probability <= 1.0)


if __name__ == "__main__":
    unittest.main()
