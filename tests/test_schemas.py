import unittest
from pydantic import ValidationError
from serving.schemas import TransactionRequest


def _valid_payload(**overrides):
    base = {
        "transaction_id": "TX_TEST_001",
        "timestamp": "2026-02-01T14:22:10Z",
        "amount": 245.50,
        "currency": "USD",
        "merchant_category": "ELECTRONICS",
        "entry_mode": "ECOMMERCE",
        "card_type": "CREDIT",
        "is_international": 1,
        "customer_age_days": 120.0,
        "tx_count_1h": 2,
        "tx_count_24h": 5,
        "avg_amount_30d": 80.0,
        "distance_from_home_km": 1500.0,
        "device_trust_score": 0.45,
        "ip_risk_score": 0.72,
    }
    base.update(overrides)
    return base


class TestSchemas(unittest.TestCase):
    def test_valid_payload_and_auto_derivation(self):
        req = TransactionRequest(**_valid_payload())
        feats = req.to_feature_dict()
        self.assertAlmostEqual(feats["amount_to_avg_ratio"], round(245.50 / 80.0, 4))
        self.assertEqual(feats["hour_of_day"], 14)

    def test_nullable_telemetry_allowed(self):
        req = TransactionRequest(**_valid_payload(device_trust_score=None, distance_from_home_km=None, merchant_category=None))
        self.assertIsNone(req.device_trust_score)

    def test_unseen_merchant_category_allowed(self):
        req = TransactionRequest(**_valid_payload(merchant_category="CRYPTO_EXCHANGE_NEW"))
        self.assertEqual(req.merchant_category, "CRYPTO_EXCHANGE_NEW")

    def test_negative_amount_rejected(self):
        with self.assertRaises(ValidationError):
            TransactionRequest(**_valid_payload(amount=-50.0))

    def test_nan_and_inf_rejected(self):
        with self.assertRaises(ValidationError):
            TransactionRequest(**_valid_payload(amount=float("nan")))
        with self.assertRaises(ValidationError):
            TransactionRequest(**_valid_payload(ip_risk_score=float("inf")))

    def test_extra_unknown_field_rejected(self):
        with self.assertRaises(ValidationError):
            TransactionRequest(**_valid_payload(is_fraud=1))


if __name__ == "__main__":
    unittest.main()
