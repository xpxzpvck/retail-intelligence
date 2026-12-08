"""SQL tests using SQLite fixtures."""
import ast
import calendar
import datetime as dt
import importlib.util
import json
import re
import sqlite3
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def query_map(file):
    tree = ast.parse((ROOT / file).read_text())
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'QUERIES' for t in n.targets))
    return eval(compile(ast.Expression(node), file, 'eval'), {'__builtins__': {}},
                {'name_expr': 'MAX(prod_name)', 'type_expr': 'MAX(product_type_name)'})


def portable(sql):
    return re.sub(r'hm\.(silver|gold)\.(\w+)', r'\1_\2', sql)


def add_months(s, n):
    if s is None:
        return None
    d = dt.date.fromisoformat(s)
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return dt.date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1])).isoformat()


class RoleCSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = sqlite3.connect(':memory:')
        cls.db.create_function('TRUNC', 2, lambda s, _: s[:7] + '-01')
        cls.db.create_function('LAST_DAY', 1, lambda s: add_months(s, 1) and
                               (dt.date.fromisoformat(add_months(s, 1)) - dt.timedelta(days=1)).isoformat())
        cls.db.create_function('ADD_MONTHS', 2, add_months)
        cls.db.execute('CREATE TABLE silver_sales_enriched (t_dat TEXT, customer_id TEXT, article_id TEXT, price REAL, sales_channel_id INTEGER, prod_name TEXT, product_type_name TEXT, product_group_name TEXT)')
        cls.db.executemany('INSERT INTO silver_sales_enriched VALUES (?,?,?,?,?,?,?,?)', [
            ('2020-06-15','c1','001',1.0,1,'A','Top','Clothing'),
            ('2020-07-01','c1','001',2.0,2,'A','Top','Clothing'),
            ('2020-07-01','c1','001',2.0,2,'A','Top','Clothing'), # repeated unit
            ('2020-07-31','c2','002',1.0,1,'B','Shoe',None),
            ('2020-08-01','c1','001',3.0,2,'A','Top','Clothing'),
            ('2020-08-31','c3','002',2.0,1,'B','Shoe',None),
            ('2020-09-05','c1','001',4.0,2,'A','Top','Clothing'),
        ])
        cls.queries = query_map('04a_gold_sales.py') | query_map('04b_gold_products.py')
        for name, sql in cls.queries.items():
            cls.db.execute(f'CREATE TABLE gold_{name} AS {portable(sql)}')

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def test_overview(self):
        self.assertEqual(self.db.execute('SELECT units_sold, revenue, unique_customers, channel_2_revenue FROM gold_sales_overview').fetchone(), (7, 15.0, 3, 11.0))

    def test_reconciliation(self):
        for name in self.queries:
            with self.subTest(table=name):
                self.assertEqual(self.db.execute(f'SELECT SUM(units_sold), SUM(revenue) FROM gold_{name}').fetchone(), (7, 15.0))

    def test_mom_partial_boundaries(self):
        self.assertEqual(self.db.execute('SELECT month_start, is_full_month, mom_revenue_growth_pct FROM gold_monthly_sales ORDER BY month_start').fetchall(), [('2020-06-01',0,None), ('2020-07-01',1,None), ('2020-08-01',1,0.0), ('2020-09-01',0,None)])

    def test_article_ids_and_unknown_categories(self):
        self.assertEqual(self.db.execute("SELECT units_sold FROM gold_product_performance WHERE article_id='001'").fetchone(), (5,))
        self.assertEqual(self.db.execute("SELECT SUM(units_sold) FROM gold_category_performance WHERE product_group_name='Unknown'").fetchone(), (2,))

    def test_seasonality_shares(self):
        for share, in self.db.execute('SELECT SUM(monthly_unit_share_pct) FROM gold_product_seasonality GROUP BY month_start'):
            self.assertAlmostEqual(share,100)

    def test_all_benchmark_queries(self):
        benchmarks = json.loads((ROOT/'bi/genie_benchmarks.json').read_text())
        self.assertEqual(len(benchmarks),20)
        for item in benchmarks:
            with self.subTest(id=item['id']):
                self.db.execute(portable(item['sql'])).fetchall()

    def test_dashboard_datasets(self):
        dash = json.loads((ROOT/'bi/retail_sales.lvdash.json').read_text())
        fields = {}
        for dataset in dash['datasets']:
            cursor = self.db.execute(portable(''.join(dataset['queryLines'])))
            fields[dataset['name']] = {d[0] for d in cursor.description}
        for item in dash['pages'][0]['layout']:
            w = item['widget']
            for q in w.get('queries', []):
                self.assertTrue({f['name'] for f in q['query']['fields']} <= fields[q['query']['datasetName']])

    def test_evaluation_pending(self):
        spec = importlib.util.spec_from_file_location('evaluation', ROOT/'04d_genie_evaluation.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        benchmarks = json.loads((ROOT/'bi/genie_benchmarks.json').read_text())
        result = module.score(benchmarks,[{'id':'Q01','status':'pass'},{'id':'Q02','status':'fail'}])
        self.assertEqual((result['passed'],result['failed'],result['pending']), (1,1,18))
        self.assertEqual(result['accuracy_reviewed'],.5)
        self.assertIsNone(module.score(benchmarks,[])['accuracy_reviewed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
