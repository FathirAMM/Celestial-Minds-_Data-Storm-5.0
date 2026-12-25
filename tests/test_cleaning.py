import unittest

import pandas as pd

from pipeline import clean_test, clean_train, feature_columns

RAW = pd.DataFrame({
    "Customer_ID": [1, 2, 3, 4, None, 6],
    "outlet_city": ["Colombo", "Kandy", "Galle", " Colombo ", "Kandy", None],
    "luxury_sales": ["100.5", "abc", "300", "50", "10", "20"],
    "fresh_sales": [1, 2, 3, 4, 5, 6],
    "dry_sales": [9, 8, 7, 6, 5, 4],
    "cluster_catgeory": ["1", "6", "99", "two", "3", "2"],
})


class CleanTrainTests(unittest.TestCase):
    def setUp(self):
        self.df = clean_train(RAW)

    def test_typo_column_renamed(self):
        self.assertIn("cluster_category", self.df.columns)
        self.assertNotIn("cluster_catgeory", self.df.columns)

    def test_only_classes_1_to_6_and_known_rows(self):
        # 99 and 'two' are invalid; the rows with no ID / no city are dropped
        self.assertEqual(self.df["Customer_ID"].tolist(), [1, 2])
        self.assertEqual(self.df["cluster_category"].tolist(), [1, 6])

    def test_bad_sales_text_becomes_empty_not_error(self):
        self.assertTrue(pd.isna(self.df.loc[1, "luxury_sales"]))
        self.assertEqual(self.df.loc[0, "luxury_sales"], 100.5)

    def test_features(self):
        self.assertEqual(feature_columns(self.df), ["outlet_city", "luxury_sales", "fresh_sales", "dry_sales"])


class CleanTestTests(unittest.TestCase):
    def test_never_drops_rows(self):
        test = RAW.drop(columns=["cluster_catgeory"])
        out = clean_test(test)
        self.assertEqual(len(out), len(test))
        self.assertEqual(out.loc[3, "outlet_city"], "Colombo")


if __name__ == "__main__":
    unittest.main()
