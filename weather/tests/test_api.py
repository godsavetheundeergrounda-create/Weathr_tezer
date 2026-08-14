import unittest

from weather.main import app


class ApiSmokeTests(unittest.TestCase):
    def test_health_route_registered(self) -> None:
        route_paths = {route.path for route in app.router.routes}
        self.assertIn("/health", route_paths)
        self.assertIn("/forecast", route_paths)


if __name__ == "__main__":
    unittest.main()
