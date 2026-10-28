# script to process data provided by Matthew Runyon for the CROPPS maize
# field trials during the 2024, 2025, & 2026 field seasons
import os
import datetime
import pprint
import numpy as np
from canopy_factory import utils


def calc_plastochron_2026(df):
    out = df.reset_index()
    out['plastochron'] = np.full((len(df), ), np.nan, dtype='float64')
    for plantid in out["plant"].unique():
        df_plant = out[out['plant'] == plantid]
        dates = np.array([
            datetime.date.fromisoformat(x) for x in df_plant['date']])
        for n in df_plant['collars'].unique():
            if np.isnan(n):
                continue
            idx_n = (df_plant['collars'] == n)
            idx_n_next = (df_plant['collars'] >= (n + 1))
            df_n = df_plant[idx_n]
            df_n_next = df_plant[idx_n_next]
            if df_n_next.empty:
                continue
            idx_min = np.argmin(dates[idx_n])
            idx_min_next = np.argmin(dates[idx_n_next])
            date_min = dates[idx_n][idx_min]
            date_min_next = dates[idx_n_next][idx_min_next]
            diff = (date_min_next - date_min).days
            out.at[df_n.index[idx_min], "plastochron"] = diff
    out = out[np.logical_not(np.isnan(out["plastochron"]))].reset_index()
    return out


default_units = {
    'length': 'cm',
    'mass': 'kg',
    'time': 'days',
    'angle': 'degrees',
}
year_metadata = {
    '2024': {
        'authors': ['Matthew Runyon'],
        'planting_date': datetime.date(year=2023, month=5, day=23),
        # 'row_spacing': utils.units.Quantity(30, "inch"),
        # Error in yggdrasil_rapidjson.units <=1.1.0.7
        'row_spacing': utils.units.Quantity(30 * 0.0254, "m"),
        'plant_spacing': utils.units.Quantity(18.3, "cm"),
    },
    '2025': {
        'authors': ['Matthew Runyon'],
        'planting_date': datetime.date(year=2025, month=5, day=27),
        'row_spacing': utils.units.Quantity(30 * 0.0254, "m"),
        'plant_spacing': utils.units.Quantity(18.3, "cm"),
    },
    '2026': {
        'authors': ['Matthew Runyon'],
        'planting_date': datetime.date(year=2026, month=5, day=14),
        'row_spacing': utils.units.Quantity(30 * 0.0254, "m"),
        'planting_density': utils.units.Quantity(30000, "acre**-1"),
    },
}
year_param = {
    '2024': [
        {
            'genotype': ['B73'],
            'fname': 'B73_WT_vs_rdla_Paired_Rows.csv',
            'component': 'Leaf',
            'idfield': 'Row',
            'regex': (
                r'^(?P<stage>[VR])(?P<n>\d+) (?P<parameter>[a-zA-Z]+)'
            ),
        },
    ],
    '2025': [
        {
            'fname': 'B73 PHKW3 rdla Paired Rows.csv',
            'idfield': 'Individual',
            'regex': (
                r'(?P<component>[a-zA-Z]+)\s+(?P<n>\d+)\s+'
                r'(?P<parameter>[a-zA-Z]+)'
            ),
        },
        {
            'fname': 'B73 PHKW3 Paired Rows Internode Length.csv',
            'idfield': 'Rem',
            'parameter': 'Length',
            'regex': r'(?P<component>[a-zA-Z]+)\s+(?P<n>\d+)',
        },
        {
            'fname': 'B73 rdla Leaf Angle.csv',
            'idfield': 'Rem',
            'noffset': 11,
            'component': 'Leaf',
            'regex': (
                r'(?P<parameter>[a-zA-Z]+)\s+Ear\s+(?P<n>[-+]\s+\d+)'
            ),
        },
    ],
    '2026': [
        {
            'fname': os.path.join('maize_2026', 'leaves.csv'),
            'idfield': 'plant',
            'nfield': 'leaf',
            'component': 'Leaf',
            'colfilter': lambda x: (
                x["units"] in ["method", "position"]
                or x["type"] and x["type"] != "max"
            ),
            'regex': (
                r'^(?P<parameter>[a-zA-Z]+)(?:_(?P<type>[^_]+))?'
                r'_(?P<units>[^_]+)$'
            ),
            'store_units': True,
        },
        {
            'fname': os.path.join('maize_2026', 'growth_stages.csv'),
            'idfield': 'plant',
            'nfield': 'collars',
            'component': 'Apex',
            'parameter': 'Plastochron',
            'regex': r'plastochron',
            'preprocess': calc_plastochron_2026,
        },
    ],
}


def process_file(x, fname=None, **kwargs):
    assert fname is not None
    if not os.path.isabs(fname):
        fname = os.path.join(utils.cfg['directories']['input'], fname)
    x.process_csv(fname, **kwargs)


def process_year(year, genotype=None, genotypic_class=None,
                 src=None, dst=None,
                 overwrite=False, debug=False):
    crop = 'maize'
    metadata = dict(year_metadata[year], year=year)
    units = default_units.copy()
    if src is None:
        src = year_param[year].copy()
    elif isinstance(src, str):
        src = [{'fname': src}]
    if not isinstance(src, list):
        src = [src]
    # if year == '2026':
    #     import glob
    #     srcdir = os.path.join(utils.cfg['directories']['input'],
    #                           'maize_2026')
    #     assert os.path.isdir(srcdir)
    #     datafiles = {
    #         os.path.splitext(os.path.basename(x))[0]: x
    #         for x in glob.glob(os.path.join(srcdir, "*.csv"))
    #     }
    #     pprint.pprint(datafiles)
    #     import pdb; pdb.set_Trace()
    x = utils.DataProcessor(crop, metadata=metadata, units=units)
    kwargs = {'debug': debug}
    if genotype:
        kwargs['genotype'] = genotype
    if genotypic_class:
        kwargs['genotypic_class'] = genotypic_class
    for isrc in src:
        for k, v in kwargs.items():
            if k not in isrc:
                isrc[k] = v
                continue
            if v != isrc[k]:
                raise ValueError(
                    f"Provided {k} ({v}) does not match the static "
                    f"value for {year}:\n{pprint.pformat(isrc)}"
                )
        process_file(x, **isrc)
    # Convert angles to relative to vertical (measured wrt horizontal)
    for idstr in x.data.keys():
        if 'LeafAngle' not in x.data[idstr]:
            continue
        for n in list(x.data[idstr]['LeafAngle'].keys()):
            x.data[idstr]['LeafAngle'][n] = (
                90 - x.data[idstr]['LeafAngle'][n]
            )
    x.write(fname=dst, overwrite=overwrite)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'year', type=str, choices=sorted(list(year_param.keys())),
        help="Year(s) to process data for",
        nargs='*',
    )
    parser.add_argument(
        '--genotype', type=str,
        help="Genotype(s) to create a file for.",
        nargs="+",
    )
    parser.add_argument(
        '--class', type=str, dest='genotypic_class',
        help="Genotypic class(es) to create a file for.",
        nargs="+",
    )
    parser.add_argument(
        '--src', type=str,
        help="Path to directory containing source data files.",
    )
    parser.add_argument(
        '--dst', type=str,
        help="Path to data file that should be created",
    )
    parser.add_argument(
        '--overwrite', action='store_true',
        help="Overwrite the existing data file",
    )
    parser.add_argument(
        '--debug', action='store_true',
        help="Enable debugging",
    )
    args = parser.parse_args()
    if len(args.year) == 0:
        args.year = sorted(list(year_metadata.keys()))
    if len(args.year) > 1:
        assert args.src is None
        assert args.dst is None
    for year in args.year:
        process_year(year, genotype=args.genotype,
                     genotypic_class=args.genotypic_class,
                     src=args.src, dst=args.dst,
                     overwrite=args.overwrite, debug=args.debug)
