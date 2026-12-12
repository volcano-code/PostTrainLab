import unittest

from posttrainlab.repair import _train_probe


class TrainProbeTests(unittest.TestCase):
    def setUp(self):
        self.public = [{"task_id": f"task-{i}"} for i in range(119)]
        self.private = [{**row, "secret": i} for i, row in enumerate(self.public)]
        self.bundle = {"split": "train", "fixture": False, "task_count": 119}

    def test_probe_is_fixed_before_generation_and_ignores_answers(self):
        tasks, private = _train_probe(self.bundle, self.public, self.private)
        self.assertEqual(len(tasks), 4)
        self.assertEqual([x["task_id"] for x in tasks], [x["task_id"] for x in private])
        self.assertEqual(tasks, _train_probe(self.bundle, self.public[::-1], self.public[::-1])[0])

    def test_no_dev_test_fixture_or_partial_population(self):
        for changed in ({"split": "dev"}, {"split": "test"}, {"fixture": True}, {"task_count": 4}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                _train_probe({**self.bundle, **changed}, self.public, self.private)
        for rows in (self.public[:-1], self.public[::-1], self.public + self.public):
            with self.assertRaises(ValueError):
                _train_probe(self.bundle, self.public, rows)
