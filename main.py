"""Run the whole pipeline for one city.

Usage: python main.py config_Paris
Same as the installed command: climate-trends config_Paris
The code is in src/climate_trends/pipeline.py.
"""

from climate_trends.pipeline import cli

if __name__ == "__main__":
    cli()
