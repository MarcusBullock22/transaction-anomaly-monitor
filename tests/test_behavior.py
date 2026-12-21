from unittest import TestCase

from monitor.detection import FEATURES, evaluate, score, train
from monitor.sample import sample


class DetectionTests(TestCase):
    def test_upload_and_demo_share_scoring(self):
        normal, data = sample()
        model = train(normal)
        demo = score(model, data)
        uploaded = score(model, data[FEATURES])
        self.assertEqual(len(demo), 510)
        self.assertTrue(uploaded.ai_anomaly.equals(demo.ai_anomaly))
        self.assertNotIn("prediction", data)
        self.assertGreater(evaluate(demo)[0], 0)
