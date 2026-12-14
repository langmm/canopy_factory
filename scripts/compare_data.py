from canopy_factory import utils
# Examples
#   pixi run python scripts/compare_data.py maize --years 2024 2025
#     --dst=compare_2024_2025.png --overwrite
#   pixi run python scripts/compare_data.py maize
#     --dst=compare_2024-2026.png --overwrite


def compare_data(crop, ids=None, years=None, dst=None,
                 overwrite=False):
    files = utils.DataProcessor.available_files(
        crop=crop, id=ids, year=years)
    data = [utils.DataProcessor.from_file(x) for x in files]
    if dst is True:
        dst = f'compare_{crop}'
        if years:
            dst += '_' + '_'.join(years)
        if ids:
            dst += '_' + '_'.join(ids)
        dst += '.png'
    data[0].plot(fname=dst, other=data[1:], overwrite=overwrite, ids=ids)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'crop', type=str,
        help="Crop to compare data for",
    )
    parser.add_argument(
        '--ids', type=str,
        help="IDs to compare",
        nargs="+",
    )
    parser.add_argument(
        '--years', type=str,
        help="Years to compare",
        nargs="+",
    )
    parser.add_argument(
        '--dst', type=str, nargs='?', const=True,
        help=(
            "Path to file where the plot should be saved. If a relative "
            "path is provided, it will be placed inside the input "
            "directory"
        )
    )
    parser.add_argument(
        '--overwrite', action='store_true',
        help="Overwrite the existing plot if it exists",
    )
    args = parser.parse_args()
    compare_data(args.crop, ids=args.ids, years=args.years,
                 dst=args.dst, overwrite=args.overwrite)
