import unittest

from linear_regression import SimpleLinearRegression


class TestSimpleLinearRegression(unittest.TestCase):
    def test_fit_and_predict_exact_line(self):
        x_train = [1, 2, 3, 4, 5]
        y_train = [3, 5, 7, 9, 11]  # y = 2x + 1

        model = SimpleLinearRegression().fit(x_train, y_train)
        predictions = model.predict([6, 7, 8])

        self.assertAlmostEqual(model.slope, 2.0)
        self.assertAlmostEqual(model.intercept, 1.0)
        self.assertEqual(predictions, [13.0, 15.0, 17.0])

    def test_r2_close_to_one(self):
        x_train = [1, 2, 3, 4, 5]
        y_train = [2.8, 5.2, 6.9, 9.1, 11.0]

        model = SimpleLinearRegression().fit(x_train, y_train)
        r2 = model.score_r2(x_train, y_train)

        self.assertGreater(r2, 0.98)

    def test_invalid_inputs(self):
        model = SimpleLinearRegression()

        with self.assertRaises(ValueError):
            model.fit([1], [2])

        with self.assertRaises(ValueError):
            model.fit([1, 1, 1], [2, 3, 4])

        with self.assertRaises(ValueError):
            model.predict([1, 2])


if __name__ == "__main__":
    unittest.main()
