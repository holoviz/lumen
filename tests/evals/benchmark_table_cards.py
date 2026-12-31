"""5,000-table synthetic project benchmark for DX52 table-card retrieval and prompt cost.

Generates 5,000 realistic synthetic tables across database/warehouse, upload,
web-table, and published document-table origins (plus access-denied decoys),
evaluates 30 paraphrased questions across FTS5, DX47 semantic tiers, and
cross-encoder reranking, and measures prompt token costs to calibrate
``TABLE_SEARCH_THRESHOLD``.

Run offline (FTS5 + deterministic concept-space semantic/reranker):
    pixi run -e test-314 python -m tests.evals.benchmark_table_cards

Optionally pass local DX47 model directories (Potion, BGE, ONNX reranker):
    pixi run -e docs-embed python -m tests.evals.benchmark_table_cards /models/potion /models/bge [/models/reranker]
"""

from __future__ import annotations

import json
import sys

from dataclasses import dataclass
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from lumen.documents.embeddings import (
    LocalEncoder, LocalReranker, Profile, SemanticIndex,
)
from lumen.documents.evals import Ranking, retrieval_metrics
from lumen.documents.table_cards import (
    ColumnCard, TableCard, TableCardIndex, TableOrigin, format_table_card,
    make_card_id,
)

# 20 distinct enterprise domains for realistic 5,000-table noise generation.
_DOMAINS = (
    ('finance', 'ledger', 'USD', ('account_code', 'fiscal_quarter', 'cost_center', 'amount_usd', 'variance_pct')),
    ('hr', 'workforce', 'hours', ('employee_band', 'department', 'office_site', 'headcount', 'tenure_years')),
    ('supply_chain', 'inventory', 'kg', ('warehouse_code', 'sku_family', 'lot_number', 'stock_kg', 'lead_time_days')),
    ('energy', 'generation', 'MWh', ('substation_id', 'feeder_zone', 'fuel_type', 'output_mwh', 'capacity_mw')),
    ('clinical', 'trials', 'mg/dL', ('cohort_code', 'clinic_site', 'visit_week', 'biomarker_mg_dl', 'adverse_flag')),
    ('aviation', 'operations', 'min', ('carrier_code', 'airport_iata', 'aircraft_type', 'delay_minutes', 'load_factor_pct')),
    ('retail', 'merchandising', 'USD', ('store_cluster', 'category_name', 'promo_code', 'gross_margin_usd', 'basket_units')),
    ('saas', 'telemetry', 'ms', ('tenant_tier', 'region_az', 'endpoint_group', 'latency_ms', 'error_rate_pct')),
    ('logistics', 'freight', 'km', ('carrier_scac', 'lane_origin', 'lane_dest', 'distance_km', 'fuel_cost_usd')),
    ('manufacturing', 'quality', 'ppm', ('plant_code', 'assembly_line', 'shift_code', 'defect_ppm', 'yield_pct')),
    ('climate', 'hydrology', 'mm', ('basin_code', 'station_id', 'elevation_m', 'rainfall_mm', 'temp_celsius')),
    ('telecom', 'network', 'Mbps', ('tower_sector', 'market_area', 'band_mhz', 'throughput_mbps', 'drop_rate_pct')),
    ('insurance', 'actuarial', 'USD', ('policy_line', 'state_code', 'risk_tier', 'loss_ratio_pct', 'claim_payout_usd')),
    ('real_estate', 'leasing', 'sq ft', ('metro_area', 'property_class', 'building_id', 'leased_sqft', 'rent_usd')),
    ('cybersecurity', 'soc', 's', ('sensor_zone', 'severity_band', 'attack_vector', 'dwell_time_sec', 'alert_count')),
    ('agriculture', 'agronomy', 'tonnes', ('parcel_id', 'crop_variety', 'soil_zone', 'harvest_tonnes', 'moisture_pct')),
    ('maritime', 'shipping', 'knots', ('vessel_imo', 'port_unlocode', 'berth_id', 'speed_knots', 'cargo_tonnes')),
    ('media', 'streaming', 'min', ('channel_tier', 'genre_group', 'device_os', 'watch_minutes', 'completion_pct')),
    ('education', 'enrollment', '%', ('campus_code', 'program_code', 'term_code', 'graduation_pct', 'tuition_usd')),
    ('municipal', 'transit', 'km/h', ('route_id', 'borough_name', 'vehicle_class', 'avg_speed_kph', 'ridership_count')),
)

_REGIONS = ('north', 'south', 'east', 'west', 'central', 'emea', 'apac', 'latam', 'na', 'nordics')
_CADENCES = ('daily', 'weekly', 'monthly', 'quarterly', 'annual', 'hourly', 'snapshot', 'archive', 'staging', 'rollup')


@dataclass(frozen=True)
class ParaphraseCase:
    case_id: str
    query: str
    target_card_id: str
    kind: str  # 'exact_hint', 'paraphrase', 'semantic_only', 'document', 'upload', 'web'
    concept_tags: tuple[str, ...] = ()


# 30 gold target tables spanning every source kind (warehouse, database, upload, web, document).
# Each has a realistic cryptic/technical table name paired with rich card metadata, and a
# paraphrased user question that NEVER copies the exact table name.
_TARGETS: tuple[tuple[TableCard, str, str, tuple[str, ...]], ...] = (
    (
        TableCard(
            make_card_id('warehouse', 'grid_interruption_log'),
            'warehouse', 'grid_interruption_log',
            caption='Utility substation blackouts, outage durations and customer restoration logs by feeder.',
            origin=TableOrigin('warehouse', 'warehouse: snowflake/ops/grid', 'warehouse', connection='snowflake/ops/grid'),
            columns=(
                ColumnCard('utility_id', 'VARCHAR', '', 'Electric utility operator code', ('PGE', 'CONED', 'ERCOT')),
                ColumnCard('outage_minutes', 'DOUBLE', 'min', 'Duration of power loss before restoration', ('42.5', '185.0'), '0..1440'),
                ColumnCard('customers_affected', 'INTEGER', 'customers', 'Households without electricity during event', ('120', '4800')),
                ColumnCard('cause_code', 'VARCHAR', '', 'Root cause category', ('storm', 'equipment', 'vegetation')),
            ),
            row_count=48210, stats_summary='48,210 rows; event_ts 2021-01-01..2025-12-31', dialect='snowflake',
        ),
        'How long do electricity blackouts last across different power utility providers?',
        'paraphrase',
        ('power_outage', 'utility', 'electricity', 'blackout', 'restoration'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'sub_attrition_cohort'),
            'warehouse', 'sub_attrition_cohort',
            caption='Monthly subscription cancellations, logo churn and retained recurring revenue by signup cohort.',
            origin=TableOrigin('warehouse', 'warehouse: bigquery/billing/saas', 'warehouse', connection='bigquery/billing/saas'),
            columns=(
                ColumnCard('cohort_month', 'DATE', '', 'Initial subscription signup month', ('2024-01-01', '2024-06-01')),
                ColumnCard('cancelled_accounts', 'INTEGER', '', 'Accounts that terminated their plan', ('14', '29')),
                ColumnCard('churn_rate_pct', 'DOUBLE', '%', 'Share of subscribers leaving in period', ('2.4', '4.1'), '0..18.5'),
                ColumnCard('mrr_lost_usd', 'DOUBLE', 'USD', 'Monthly recurring revenue lost to cancellation', ('12400', '31800')),
            ),
            row_count=1420, stats_summary='1,420 rows; cohort_month 2022-01..2025-12', dialect='bigquery',
        ),
        'Which signup cohorts lose the largest share of paying subscribers each month?',
        'paraphrase',
        ('churn', 'attrition', 'subscription', 'cancellation', 'retention'),
    ),
    (
        TableCard(
            make_card_id('hospital_db', 'ed_triage_waits'),
            'hospital_db', 'ed_triage_waits',
            caption='Emergency room patient arrival-to-physician wait times and bed occupancy by ward.',
            origin=TableOrigin('database', 'database: postgresql://hospital-prod/clinical', 'hospital_db', connection='postgresql://hospital-prod/clinical'),
            columns=(
                ColumnCard('ward_name', 'VARCHAR', '', 'Hospital emergency unit', ('trauma', 'pediatric', 'cardiac')),
                ColumnCard('wait_minutes', 'INTEGER', 'min', 'Minutes from check-in to doctor exam', ('18', '74', '115'), '1..420'),
                ColumnCard('acuity_level', 'INTEGER', '', 'ESI triage severity 1 to 5', ('1', '2', '3')),
                ColumnCard('bed_occupancy_pct', 'DOUBLE', '%', 'Share of ward beds occupied', ('84.2', '96.5')),
            ),
            row_count=192400, stats_summary='192,400 rows; arrival_ts 2023-01-01..2025-12-31', dialect='postgres',
        ),
        'How long do patients wait to see a doctor in the emergency department by hospital wing?',
        'paraphrase',
        ('hospital', 'emergency', 'triage', 'wait_time', 'patient'),
    ),
    (
        TableCard(
            make_card_id('upload_q4_travel', 'corp_airfare_claims'),
            'upload_q4_travel', 'corp_airfare_claims',
            caption='Employee domestic and international flight expense reimbursements and cabin class.',
            origin=TableOrigin('upload', 'upload: Q4_Travel_Expenses.xlsx (sheet Airfare)', 'upload_q4_travel', file='Q4_Travel_Expenses.xlsx'),
            columns=(
                ColumnCard('cost_center', 'VARCHAR', '', 'Department budget code', ('ENG-10', 'SALES-22')),
                ColumnCard('ticket_cost_eur', 'DOUBLE', 'EUR', 'Reimbursed airline fare in euros', ('412.50', '1890.00'), '65..6200'),
                ColumnCard('cabin_class', 'VARCHAR', '', 'Ticket class booked', ('economy', 'business')),
                ColumnCard('route_pair', 'VARCHAR', '', 'Departure and arrival airports', ('FRA-JFK', 'LHR-SFO')),
            ),
            row_count=842, stats_summary='842 rows (uploaded Excel workbook)', dialect='duckdb',
        ),
        'Where is the uploaded spreadsheet with reimbursed employee flight tickets in euros?',
        'upload',
        ('travel', 'airfare', 'expense', 'reimbursement', 'flight_ticket'),
    ),
    (
        TableCard(
            make_card_id('web_usgs_minerals', 'lithium_world_output'),
            'web_usgs_minerals', 'lithium_world_output',
            caption='Global mine production and proven reserves of lithium by producing country.',
            origin=TableOrigin('web', 'web: https://minerals.usgs.gov/mcs/lithium-table.html', 'web_usgs_minerals', url='https://minerals.usgs.gov/mcs/lithium-table.html'),
            columns=(
                ColumnCard('country', 'VARCHAR', '', 'Producing nation', ('Australia', 'Chile', 'China', 'Argentina')),
                ColumnCard('mine_output_tonnes', 'DOUBLE', 'tonnes', 'Annual lithium extracted in metric tons', ('86000', '44000')),
                ColumnCard('reserves_tonnes', 'DOUBLE', 'tonnes', 'Estimated economic reserves', ('9300000', '6200000')),
            ),
            row_count=14, stats_summary='14 rows (web HTML table)', dialect='duckdb',
        ),
        'Which web table shows annual lithium mining output and reserves by nation?',
        'web',
        ('lithium', 'mining', 'reserves', 'country', 'minerals'),
    ),
    (
        TableCard(
            make_card_id('document_aaa111', 'cobalt_refinery_capacity'),
            'document_aaa111', 'cobalt_refinery_capacity',
            caption='Table 4: Refined cobalt smelter capacity and utilization rates by region.',
            origin=TableOrigin('document', 'PDF: Critical-Minerals-2025.pdf (page 14)', 'document_aaa111', file='Critical-Minerals-2025.pdf', page=14, pages=(14,), document_id='doc_cobalt', publication_ref='document_aaa111'),
            columns=(
                ColumnCard('region', 'text', '', 'Refining region', ('China', 'Finland', 'Canada', 'Japan')),
                ColumnCard('capacity_kt', 'decimal', 'kt', 'Annual smelter capacity (kt)', ('142.5', '18.2')),
                ColumnCard('utilization_pct', 'decimal', '%', 'Refinery utilization (%)', ('81.4', '69.0')),
            ),
            row_count=8, stats_summary='8 rows (published document table)',
            surrounding_heading='Section 3.2 Battery Supply Chain Bottlenecks',
            surrounding_text='Global battery cathode manufacturers remain concentrated in East Asian cobalt refineries, where smelter utilization exceeded 80 percent.',
            dialect='duckdb',
        ),
        'Find the PDF table about battery cathode cobalt smelter capacity and refinery utilization.',
        'document',
        ('cobalt', 'smelter', 'refinery', 'battery', 'cathode'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'cold_chain_excursions'),
            'warehouse', 'cold_chain_excursions',
            caption='Refrigerated vaccine shipment temperature breaches and spoilage alerts in transit.',
            origin=TableOrigin('warehouse', 'warehouse: snowflake/pharma/coldchain', 'warehouse', connection='snowflake/pharma/coldchain'),
            columns=(
                ColumnCard('shipment_id', 'VARCHAR', '', 'Cold chain consignment ID', ('CC-8821', 'CC-9044')),
                ColumnCard('peak_temp_celsius', 'DOUBLE', 'C', 'Highest recorded cargo probe temperature', ('9.4', '14.2'), '-70..22'),
                ColumnCard('breach_minutes', 'INTEGER', 'min', 'Duration outside 2-8 C range', ('35', '120')),
                ColumnCard('spoilage_flag', 'BOOLEAN', '', 'Whether vials were discarded', ('true', 'false')),
            ),
            row_count=6310, stats_summary='6,310 rows; recorded_at 2024-01..2025-12', dialect='snowflake',
        ),
        'Where are the temperature breaches that spoiled refrigerated vaccine shipments?',
        'paraphrase',
        ('vaccine', 'cold_chain', 'temperature', 'spoilage', 'refrigerated'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'turbine_curtailment_mwh'),
            'warehouse', 'turbine_curtailment_mwh',
            caption='Wind farm curtailed energy losses due to grid congestion and negative wholesale prices.',
            origin=TableOrigin('warehouse', 'warehouse: duckdb/renewables.duckdb', 'warehouse', connection='duckdb/renewables.duckdb'),
            columns=(
                ColumnCard('wind_farm', 'VARCHAR', '', 'Wind park identifier', ('Roscoe', 'Alta', 'Hornsea')),
                ColumnCard('curtailed_mwh', 'DOUBLE', 'MWh', 'Lost wind generation from dispatch curtailment', ('312.4', '1280.0')),
                ColumnCard('congestion_reason', 'VARCHAR', '', 'Curtailment trigger', ('transmission', 'negative_price')),
            ),
            row_count=22450, stats_summary='22,450 rows; date 2023-01..2025-12', dialect='duckdb',
        ),
        'How much wind power generation was wasted because of transmission congestion?',
        'paraphrase',
        ('wind', 'curtailment', 'congestion', 'wasted_generation', 'turbine'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'port_berth_dwell'),
            'warehouse', 'port_berth_dwell',
            caption='Container vessel anchorage waiting hours and crane unloading productivity per terminal.',
            origin=TableOrigin('warehouse', 'warehouse: bigquery/maritime/ports', 'warehouse', connection='bigquery/maritime/ports'),
            columns=(
                ColumnCard('port_name', 'VARCHAR', '', 'Seaport terminal', ('Rotterdam', 'Los Angeles', 'Singapore')),
                ColumnCard('anchorage_hours', 'DOUBLE', 'h', 'Hours ships waited outside berth', ('14.2', '63.5')),
                ColumnCard('crane_moves_per_hr', 'DOUBLE', 'moves/h', 'Container lifts per crane hour', ('28.5', '34.0')),
            ),
            row_count=15800, stats_summary='15,800 rows; call_date 2022-01..2025-12', dialect='bigquery',
        ),
        'How many hours do cargo container ships wait at anchor before unloading at each seaport?',
        'paraphrase',
        ('port', 'container_ship', 'anchorage', 'berth', 'unloading'),
    ),
    (
        TableCard(
            make_card_id('finance_db', 'vendor_invoice_aging'),
            'finance_db', 'vendor_invoice_aging',
            caption='Accounts payable overdue supplier bills grouped by 30/60/90 day delinquency buckets.',
            origin=TableOrigin('database', 'database: postgresql://erp-prod/ap', 'finance_db', connection='postgresql://erp-prod/ap'),
            columns=(
                ColumnCard('supplier_name', 'VARCHAR', '', 'Vendor legal entity', ('Acme Steel', 'Nordic Pumps')),
                ColumnCard('past_due_usd', 'DOUBLE', 'USD', 'Unpaid invoice balance past terms', ('18400', '92500')),
                ColumnCard('days_overdue', 'INTEGER', 'days', 'Days past payment due date', ('34', '95')),
                ColumnCard('aging_bucket', 'VARCHAR', '', 'Delinquency bucket', ('31-60', '61-90', '90+')),
            ),
            row_count=9410, stats_summary='9,410 rows; invoice_date 2024-01..2025-12', dialect='postgres',
        ),
        'Which suppliers have the largest overdue unpaid bills past 90 days in accounts payable?',
        'paraphrase',
        ('accounts_payable', 'overdue', 'invoice', 'supplier', 'delinquency'),
    ),
    (
        TableCard(
            make_card_id('upload_emissions', 'scope3_freight_co2'),
            'upload_emissions', 'scope3_freight_co2',
            caption='Carbon footprint of inbound sea, air and road deliveries in metric tons CO2 equivalent.',
            origin=TableOrigin('upload', 'upload: scope3_logistics_audit.csv', 'upload_emissions', file='scope3_logistics_audit.csv'),
            columns=(
                ColumnCard('transport_mode', 'VARCHAR', '', 'Freight mode', ('air', 'ocean', 'truck', 'rail')),
                ColumnCard('emissions_tco2e', 'DOUBLE', 'tCO2e', 'Greenhouse gas emissions (tCO2e)', ('412.8', '1850.3')),
                ColumnCard('tonne_km', 'DOUBLE', 't-km', 'Freight activity volume', ('820000', '19400000')),
            ),
            row_count=3180, stats_summary='3,180 rows (uploaded CSV)', dialect='duckdb',
        ),
        'Find the uploaded CSV tracking greenhouse gas carbon emissions from air and ocean freight.',
        'upload',
        ('carbon', 'emissions', 'scope3', 'greenhouse_gas', 'freight_co2'),
    ),
    (
        TableCard(
            make_card_id('document_bbb222', 'bridge_load_ratings'),
            'document_bbb222', 'bridge_load_ratings',
            caption='Table 7: Structural steel highway bridge span load ratings and deck deterioration scores.',
            origin=TableOrigin('document', 'PDF: DOT-Infrastructure-Audit-2025.pdf (page 29)', 'document_bbb222', file='DOT-Infrastructure-Audit-2025.pdf', page=29, pages=(29, 30), document_id='doc_bridges', publication_ref='document_bbb222'),
            columns=(
                ColumnCard('bridge_id', 'text', '', 'Highway span identifier', ('I95-042', 'US1-118')),
                ColumnCard('max_load_tonnes', 'decimal', 'tonnes', 'Maximum safe axle load (tonnes)', ('36.0', '22.5')),
                ColumnCard('deck_rating', 'integer', '', 'Condition score 0 to 9', ('4', '7')),
            ),
            row_count=42, stats_summary='42 rows (published document table)',
            surrounding_heading='Chapter 4 Aging Highway Overpasses',
            surrounding_text='Twelve steel truss overpasses showed concrete deck spalling requiring weight postings below legal truck limits.',
            dialect='duckdb',
        ),
        'Show the published PDF table of highway overpass weight limits and deck condition scores.',
        'document',
        ('bridge', 'overpass', 'load_rating', 'highway', 'deck_deterioration'),
    ),
    (
        TableCard(
            make_card_id('web_ecb_rates', 'euro_policy_rates'),
            'web_ecb_rates', 'euro_policy_rates',
            caption='European Central Bank deposit facility, refinancing and marginal lending interest rates.',
            origin=TableOrigin('web', 'web: https://www.ecb.europa.eu/stats/key-interest-rates.html', 'web_ecb_rates', url='https://www.ecb.europa.eu/stats/key-interest-rates.html'),
            columns=(
                ColumnCard('effective_date', 'DATE', '', 'Rate decision effective date', ('2024-06-12', '2024-09-18')),
                ColumnCard('deposit_rate_pct', 'DOUBLE', '%', 'ECB deposit facility rate (%)', ('3.75', '3.50')),
                ColumnCard('main_refi_pct', 'DOUBLE', '%', 'Main refinancing operations rate (%)', ('4.25', '3.65')),
            ),
            row_count=68, stats_summary='68 rows (web HTML table)', dialect='duckdb',
        ),
        'Where is the web page table of European Central Bank deposit and refinancing interest rates?',
        'web',
        ('ecb', 'central_bank', 'interest_rate', 'deposit_facility', 'euro'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'fab_wafer_scrap'),
            'warehouse', 'fab_wafer_scrap',
            caption='Semiconductor cleanroom silicon wafer lithography defects and die yield loss per lot.',
            origin=TableOrigin('warehouse', 'warehouse: snowflake/fab/metrology', 'warehouse', connection='snowflake/fab/metrology'),
            columns=(
                ColumnCard('process_node_nm', 'INTEGER', 'nm', 'Lithography feature size in nanometers', ('3', '5', '7')),
                ColumnCard('die_yield_pct', 'DOUBLE', '%', 'Percentage of functional chips per wafer', ('78.4', '91.2')),
                ColumnCard('defect_density', 'DOUBLE', 'defects/cm2', 'Particle flaws per square centimeter', ('0.14', '0.32')),
            ),
            row_count=34100, stats_summary='34,100 rows; lot_ts 2024-01..2025-12', dialect='snowflake',
        ),
        'What is the functional chip yield and defect rate across semiconductor silicon wafer lots?',
        'paraphrase',
        ('semiconductor', 'wafer', 'lithography', 'chip_yield', 'cleanroom'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'wildfire_smoke_aqi'),
            'warehouse', 'wildfire_smoke_aqi',
            caption='Hourly fine particulate matter PM2.5 air quality readings during wildfire smoke events.',
            origin=TableOrigin('warehouse', 'warehouse: bigquery/env/air_quality', 'warehouse', connection='bigquery/env/air_quality'),
            columns=(
                ColumnCard('monitor_city', 'VARCHAR', '', 'Air monitoring station city', ('Seattle', 'Portland', 'Sacramento')),
                ColumnCard('pm25_ug_m3', 'DOUBLE', 'ug/m3', 'Fine particulate concentration (ug/m3)', ('145.2', '268.0')),
                ColumnCard('aqi_category', 'VARCHAR', '', 'EPA air quality band', ('Unhealthy', 'Hazardous')),
            ),
            row_count=280400, stats_summary='280,400 rows; observed_at 2021-07..2025-10', dialect='bigquery',
        ),
        'Which cities had hazardous fine particulate PM2.5 pollution during forest fire smoke plumes?',
        'paraphrase',
        ('wildfire', 'smoke', 'pm25', 'air_quality', 'particulate'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'loan_prepayment_cpr'),
            'warehouse', 'loan_prepayment_cpr',
            caption='Residential mortgage pool conditional prepayment rates and refinance speeds by coupon.',
            origin=TableOrigin('warehouse', 'warehouse: snowflake/credit/mbs', 'warehouse', connection='snowflake/credit/mbs'),
            columns=(
                ColumnCard('coupon_pct', 'DOUBLE', '%', 'Mortgage note interest rate', ('3.5', '6.75')),
                ColumnCard('cpr_pct', 'DOUBLE', '%', 'Annualized early payoff rate (%)', ('6.2', '18.4')),
                ColumnCard('refi_incentive_bps', 'INTEGER', 'bps', 'Spread over current market rate in basis points', ('-50', '125')),
            ),
            row_count=18900, stats_summary='18,900 rows; factor_date 2020-01..2025-12', dialect='snowflake',
        ),
        'How fast are home mortgages paying off early when borrowers refinance?',
        'paraphrase',
        ('mortgage', 'prepayment', 'refinance', 'cpr', 'home_loan'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'soil_nitrate_runoff'),
            'warehouse', 'soil_nitrate_runoff',
            caption='Agricultural watershed fertilizer nitrate leaching measurements in river tributaries.',
            origin=TableOrigin('database', 'database: postgresql://env-db/watershed', 'warehouse', connection='postgresql://env-db/watershed'),
            columns=(
                ColumnCard('tributary_name', 'VARCHAR', '', 'Stream or river branch', ('Des Moines', 'Cedar', 'Skunk')),
                ColumnCard('nitrate_mg_l', 'DOUBLE', 'mg/L', 'Dissolved nitrate concentration (mg/L)', ('11.4', '16.8')),
                ColumnCard('fertilizer_kg_ha', 'DOUBLE', 'kg/ha', 'Upstream nitrogen applied per hectare', ('165', '210')),
            ),
            row_count=12600, stats_summary='12,600 rows; sample_date 2020-04..2025-11', dialect='postgres',
        ),
        'Measure nitrogen fertilizer runoff concentrations entering agricultural river streams.',
        'paraphrase',
        ('nitrate', 'fertilizer', 'runoff', 'watershed', 'tributary'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'checkout_ab_lift'),
            'warehouse', 'checkout_ab_lift',
            caption='Online shopping cart experiment conversion rates and checkout abandonment by variant.',
            origin=TableOrigin('warehouse', 'warehouse: bigquery/growth/experiments', 'warehouse', connection='bigquery/growth/experiments'),
            columns=(
                ColumnCard('experiment_key', 'VARCHAR', '', 'A/B test identifier', ('one_click_pay', 'guest_checkout')),
                ColumnCard('conversion_pct', 'DOUBLE', '%', 'Completed purchase rate (%)', ('3.8', '4.4')),
                ColumnCard('cart_abandon_pct', 'DOUBLE', '%', 'Shoppers dropping before payment (%)', ('68.2', '61.5')),
            ),
            row_count=960, stats_summary='960 rows; run_date 2024-01..2025-12', dialect='bigquery',
        ),
        'Which e-commerce experiment reduced shopping cart abandonment and boosted purchase conversion?',
        'paraphrase',
        ('checkout', 'cart_abandonment', 'ab_test', 'conversion', 'ecommerce'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'ev_charger_uptime'),
            'warehouse', 'ev_charger_uptime',
            caption='Public DC fast electric vehicle charging stall availability, fault codes and session kWh.',
            origin=TableOrigin('warehouse', 'warehouse: duckdb/mobility.duckdb', 'warehouse', connection='duckdb/mobility.duckdb'),
            columns=(
                ColumnCard('operator_brand', 'VARCHAR', '', 'Charging network', ('Ionity', 'Supercharger', 'Fastned')),
                ColumnCard('uptime_pct', 'DOUBLE', '%', 'Percentage of time stalls are operational', ('94.5', '99.2')),
                ColumnCard('energy_kwh', 'DOUBLE', 'kWh', 'Electricity delivered per charge session', ('38.4', '62.1')),
            ),
            row_count=74300, stats_summary='74,300 rows; day 2024-01..2025-12', dialect='duckdb',
        ),
        'What is the operational reliability and delivered kWh of public fast EV charging stations?',
        'paraphrase',
        ('ev_charger', 'electric_vehicle', 'charging_station', 'uptime', 'kwh'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'phishing_click_drills'),
            'warehouse', 'phishing_click_drills',
            caption='Simulated corporate email phishing campaigns, click-through failures and reporting rates.',
            origin=TableOrigin('database', 'database: postgresql://secops/awareness', 'warehouse', connection='postgresql://secops/awareness'),
            columns=(
                ColumnCard('campaign_theme', 'VARCHAR', '', 'Lure template category', ('payroll_update', 'mfa_reset')),
                ColumnCard('clicked_pct', 'DOUBLE', '%', 'Staff who clicked simulated malicious link', ('4.2', '11.8')),
                ColumnCard('reported_pct', 'DOUBLE', '%', 'Staff who flagged email to security', ('58.0', '73.5')),
            ),
            row_count=420, stats_summary='420 rows; drill_date 2023-01..2025-12', dialect='postgres',
        ),
        'What share of employees fell for simulated malicious email lures versus reporting them to security?',
        'paraphrase',
        ('phishing', 'security_awareness', 'malicious_email', 'click_rate', 'soc_drill'),
    ),
    (
        TableCard(
            make_card_id('document_ccc333', 'coral_bleaching_surveys'),
            'document_ccc333', 'coral_bleaching_surveys',
            caption='Table 2: Reef transect live coral cover and thermal stress bleaching severity.',
            origin=TableOrigin('document', 'PDF: Great-Barrier-Reef-Survey-2025.pdf (page 8)', 'document_ccc333', file='Great-Barrier-Reef-Survey-2025.pdf', page=8, pages=(8,), document_id='doc_reef', publication_ref='document_ccc333'),
            columns=(
                ColumnCard('reef_sector', 'text', '', 'Marine survey zone', ('Northern', 'Central', 'Southern')),
                ColumnCard('live_cover_pct', 'decimal', '%', 'Live hard coral coverage (%)', ('26.4', '39.1')),
                ColumnCard('bleaching_pct', 'decimal', '%', 'Colonies exhibiting thermal bleaching (%)', ('48.0', '19.5')),
            ),
            row_count=24, stats_summary='24 rows (published document table)',
            surrounding_heading='Marine Heatwave Impact on Shallow Reefs',
            surrounding_text='Underwater dive transects documented severe coral whitening following six degree heating weeks.',
            dialect='duckdb',
        ),
        'Find the marine survey PDF table documenting ocean heatwave coral whitening across reef zones.',
        'document',
        ('coral', 'bleaching', 'reef', 'marine_heatwave', 'transect'),
    ),
    (
        TableCard(
            make_card_id('upload_payroll', 'shift_overtime_hours'),
            'upload_payroll', 'shift_overtime_hours',
            caption='Factory floor night-shift overtime labor hours and premium pay by manufacturing plant.',
            origin=TableOrigin('upload', 'upload: plant_overtime_2025.csv', 'upload_payroll', file='plant_overtime_2025.csv'),
            columns=(
                ColumnCard('plant_city', 'VARCHAR', '', 'Factory location', ('Detroit', 'Stuttgart', 'Monterrey')),
                ColumnCard('overtime_hours', 'DOUBLE', 'h', 'Extra hours worked beyond standard shift', ('410.5', '980.0')),
                ColumnCard('overtime_pay_usd', 'DOUBLE', 'USD', 'Overtime wage premium cost', ('24600', '58900')),
            ),
            row_count=620, stats_summary='620 rows (uploaded CSV)', dialect='duckdb',
        ),
        'Which uploaded file tracks extra night-shift factory labor hours and overtime wage costs?',
        'upload',
        ('overtime', 'factory_shift', 'labor_hours', 'wage_premium', 'payroll'),
    ),
    (
        TableCard(
            make_card_id('web_faa_delays', 'tarmac_hold_incidents'),
            'web_faa_delays', 'tarmac_hold_incidents',
            caption='Commercial flights held on airport tarmac over three hours without gate access.',
            origin=TableOrigin('web', 'web: https://www.transportation.gov/airconsumer/tarmac-delays.html', 'web_faa_delays', url='https://www.transportation.gov/airconsumer/tarmac-delays.html'),
            columns=(
                ColumnCard('airline', 'VARCHAR', '', 'Operating air carrier', ('Delta', 'United', 'American')),
                ColumnCard('airport_code', 'VARCHAR', '', 'Airport IATA code', ('JFK', 'ORD', 'DFW')),
                ColumnCard('tarmac_minutes', 'INTEGER', 'min', 'Minutes passengers sat on runway/apron', ('194', '238')),
            ),
            row_count=315, stats_summary='315 rows (web HTML table)', dialect='duckdb',
        ),
        'Look up the government web table listing commercial planes stuck on airport runways for over 3 hours.',
        'web',
        ('tarmac', 'runway_delay', 'airline', 'stranded_flight', 'aviation_incident'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'gpu_cluster_utilization'),
            'warehouse', 'gpu_cluster_utilization',
            caption='AI training cluster GPU tensor core utilization, HBM memory saturation and job queue wait.',
            origin=TableOrigin('warehouse', 'warehouse: clickhouse/ml_infra/telemetry', 'warehouse', connection='clickhouse/ml_infra/telemetry'),
            columns=(
                ColumnCard('cluster_name', 'VARCHAR', '', 'Compute cluster', ('h100-us-west', 'b200-eu-north')),
                ColumnCard('gpu_util_pct', 'DOUBLE', '%', 'Active GPU compute utilization (%)', ('64.8', '92.1')),
                ColumnCard('hbm_used_gb', 'DOUBLE', 'GB', 'High-bandwidth GPU memory consumed', ('58.2', '76.4')),
                ColumnCard('queue_wait_min', 'DOUBLE', 'min', 'Scheduler wait time before job launch', ('4.5', '47.0')),
            ),
            row_count=112000, stats_summary='112,000 rows; ts 2025-01..2025-12', dialect='clickhouse',
        ),
        'Check AI model training cluster GPU memory usage and job scheduling queue delays.',
        'paraphrase',
        ('gpu', 'cluster', 'hbm_memory', 'ml_training', 'queue_wait'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'antibiotic_stewardship'),
            'warehouse', 'antibiotic_stewardship',
            caption='Inpatient broad-spectrum antibiotic days of therapy per 1,000 patient-days and MRSA resistance.',
            origin=TableOrigin('database', 'database: postgresql://hospital-prod/pharmacy', 'warehouse', connection='postgresql://hospital-prod/pharmacy'),
            columns=(
                ColumnCard('drug_class', 'VARCHAR', '', 'Antimicrobial agent group', ('carbapenem', 'vancomycin', 'fluoroquinolone')),
                ColumnCard('dot_per_1000', 'DOUBLE', 'DOT/1000', 'Days of therapy per 1,000 patient-days', ('42.1', '88.5')),
                ColumnCard('resistant_isolates_pct', 'DOUBLE', '%', 'Bacterial cultures resistant to agent (%)', ('12.4', '29.0')),
            ),
            row_count=2840, stats_summary='2,840 rows; quarter 2022-Q1..2025-Q4', dialect='postgres',
        ),
        'Track hospital antimicrobial drug prescribing intensity and bacterial resistance shares.',
        'paraphrase',
        ('antibiotic', 'antimicrobial', 'resistance', 'mrsa', 'inpatient_pharmacy'),
    ),
    # 5 pure semantic paraphrases with almost zero literal word overlap (tests dense + reranker lift!)
    (
        TableCard(
            make_card_id('warehouse', 'op_041_mtbf'),
            'warehouse', 'op_041_mtbf',
            caption='Mean time between mechanical breakdowns and spare-part swap cadence for CNC spindles.',
            origin=TableOrigin('warehouse', 'warehouse: snowflake/factory/reliability', 'warehouse', connection='snowflake/factory/reliability'),
            columns=(
                ColumnCard('spindle_model', 'VARCHAR', '', 'Machining head SKU', ('HSK-63A', 'BT-40')),
                ColumnCard('mtbf_hours', 'DOUBLE', 'h', 'Average runtime prior to breakdown', ('1840', '3120')),
                ColumnCard('bearing_swaps', 'INTEGER', '', 'Count of bearing replacements', ('3', '7')),
            ),
            row_count=4100, stats_summary='4,100 rows; inspected 2024-01..2025-12', dialect='snowflake',
        ),
        'How often do milling machine motors fail before needing preventative servicing?',
        'semantic_only',
        ('cnc_reliability', 'spindle_failure', 'mtbf', 'machining_maintenance'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'fx_hedge_mtm'),
            'warehouse', 'fx_hedge_mtm',
            caption='Foreign exchange forward contract mark-to-market valuation and currency notional exposure.',
            origin=TableOrigin('warehouse', 'warehouse: snowflake/treasury/derivatives', 'warehouse', connection='snowflake/treasury/derivatives'),
            columns=(
                ColumnCard('currency_pair', 'VARCHAR', '', 'Cross currency pair', ('EURUSD', 'USDJPY', 'GBPUSD')),
                ColumnCard('notional_usd', 'DOUBLE', 'USD', 'Hedged contract principal', ('5000000', '12500000')),
                ColumnCard('mtm_pnl_usd', 'DOUBLE', 'USD', 'Unrealized mark-to-market gain or loss', ('-142000', '318000')),
            ),
            row_count=7600, stats_summary='7,600 rows; val_date 2024-01..2025-12', dialect='snowflake',
        ),
        'What is our treasury exposure to overseas currency swings on derivative contracts?',
        'semantic_only',
        ('fx_hedge', 'currency_derivatives', 'treasury_exposure', 'mark_to_market'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'aquifer_piezometer'),
            'warehouse', 'aquifer_piezometer',
            caption='Subsurface borehole groundwater table depth and seasonal recharge drawdown in meters.',
            origin=TableOrigin('database', 'database: postgresql://geo/hydro', 'warehouse', connection='postgresql://geo/hydro'),
            columns=(
                ColumnCard('borehole_id', 'VARCHAR', '', 'Monitoring well identifier', ('PZ-104', 'PZ-219')),
                ColumnCard('depth_to_water_m', 'DOUBLE', 'm', 'Vertical depth to water table (m)', ('18.4', '46.2')),
                ColumnCard('drawdown_m', 'DOUBLE', 'm', 'Seasonal aquifer drop (m)', ('1.8', '6.4')),
            ),
            row_count=31900, stats_summary='31,900 rows; reading_date 2020-01..2025-12', dialect='postgres',
        ),
        'How rapidly are underground well water levels dropping during dry seasons?',
        'semantic_only',
        ('groundwater', 'aquifer', 'borehole_depth', 'well_drawdown'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'api_p99_slo_burn'),
            'warehouse', 'api_p99_slo_burn',
            caption='Microservice error-budget consumption and tail response latency alerts per tier-1 service.',
            origin=TableOrigin('warehouse', 'warehouse: clickhouse/sre/slo', 'warehouse', connection='clickhouse/sre/slo'),
            columns=(
                ColumnCard('service_slug', 'VARCHAR', '', 'Backend service name', ('payments-api', 'auth-gateway')),
                ColumnCard('p99_latency_ms', 'DOUBLE', 'ms', '99th percentile request duration', ('142', '890')),
                ColumnCard('budget_burn_rate', 'DOUBLE', 'x', 'Error budget depletion multiplier', ('0.8', '4.6')),
            ),
            row_count=58400, stats_summary='58,400 rows; window 2025-01..2025-12', dialect='clickhouse',
        ),
        'Which backend endpoints are slowest at the 99th percentile and exhausting reliability budgets?',
        'semantic_only',
        ('slo_burn', 'tail_latency', 'microservice_reliability', 'error_budget'),
    ),
    (
        TableCard(
            make_card_id('warehouse', 'bee_colony_losses'),
            'warehouse', 'bee_colony_losses',
            caption='Commercial apiary overwinter hive mortality, varroa mite prevalence and pollination rentals.',
            origin=TableOrigin('upload', 'upload: usda_apiculture_2025.csv', 'warehouse', file='usda_apiculture_2025.csv'),
            columns=(
                ColumnCard('state', 'VARCHAR', '', 'US state', ('California', 'North Dakota', 'Florida')),
                ColumnCard('winter_loss_pct', 'DOUBLE', '%', 'Colonies lost over winter (%)', ('31.2', '44.8')),
                ColumnCard('varroa_pct', 'DOUBLE', '%', 'Hives infested with varroa mites (%)', ('48.5', '61.0')),
            ),
            row_count=510, stats_summary='510 rows (uploaded CSV)', dialect='duckdb',
        ),
        'What percentage of honeybee hives died during winter due to parasitic mites?',
        'semantic_only',
        ('honeybee', 'apiary_mortality', 'varroa_mite', 'pollinator_loss'),
    ),
)

_NEGATIVES = (
    'Show me medieval castle stone masonry repair receipts from 1340',
    'List Martian rover soil basalt spectra collected in Jezero Crater',
    'Compare violin luthier varnish recipes across 18th century Cremona workshops',
    'Find ancient Sumerian cuneiform barley ration tablet translations',
    'Query deep-sea hydrothermal vent tube worm hemoglobin sequences',
)


def build_synthetic_5000_project(total_tables: int = 5000) -> tuple[list[TableCard], list[TableCard], list[ParaphraseCase]]:
    """Build ``total_tables`` authorized synthetic cards, 25 denied decoy cards, and 30 paraphrased cases."""
    targets = [card.with_fingerprint() for card, _, _, _ in _TARGETS]
    cases = [
        ParaphraseCase(f'q{i:02d}', query, card.card_id, kind, tags)
        for i, (card, query, kind, tags) in enumerate(_TARGETS, 1)
    ]

    # 25 access-denied decoy tables with wording even closer to the paraphrased questions.
    denied_decoys: list[TableCard] = []
    for i, (card, query, _, _) in enumerate(_TARGETS[:25], 1):
        decoy = TableCard(
            card_id=make_card_id('restricted_vault', f'secret_exact_{i:02d}_{card.name}'),
            source_ref='restricted_vault',
            name=f'secret_exact_{i:02d}_{card.name}',
            caption=f'RESTRICTED CONFIDENTIAL: {query}',
            origin=TableOrigin('warehouse', 'warehouse: restricted/vault', 'restricted_vault', connection='restricted/vault'),
            columns=card.columns,
            row_count=card.row_count,
            stats_summary=card.stats_summary,
            surrounding_heading=card.surrounding_heading,
            surrounding_text=card.surrounding_text,
            dialect='snowflake',
        ).with_fingerprint()
        denied_decoys.append(decoy)

    noise_count = max(0, total_tables - len(targets))
    noise: list[TableCard] = []
    for i in range(noise_count):
        domain, entity, unit, col_names = _DOMAINS[i % len(_DOMAINS)]
        region = _REGIONS[(i // len(_DOMAINS)) % len(_REGIONS)]
        cadence = _CADENCES[(i // (len(_DOMAINS) * len(_REGIONS))) % len(_CADENCES)]
        serial = i + 1
        bucket = i % 20
        if bucket < 16:
            source_ref = f'wh_{domain}'
            origin = TableOrigin('warehouse', f'warehouse: snowflake/{domain}/{region}', source_ref, connection=f'snowflake/{domain}/{region}')
            dialect = 'snowflake'
            heading = surrounding = ''
        elif bucket < 18:
            source_ref = f'upload_{domain}_{serial % 40}'
            origin = TableOrigin('upload', f'upload: {domain}_{region}_{serial % 40}.xlsx', source_ref, file=f'{domain}_{region}_{serial % 40}.xlsx')
            dialect = 'duckdb'
            heading = surrounding = ''
        elif bucket == 18:
            source_ref = f'web_{domain}'
            url = f'https://data.example.org/{domain}/{region}/{cadence}_{serial}.html'
            origin = TableOrigin('web', f'web: {url}', source_ref, url=url)
            dialect = 'duckdb'
            heading = surrounding = ''
        else:
            source_ref = f'document_pub_{serial:04d}'
            page = (serial % 40) + 1
            origin = TableOrigin(
                'document', f'PDF: {domain}-{region}-report-2025.pdf (page {page})', source_ref,
                file=f'{domain}-{region}-report-2025.pdf', page=page, pages=(page,),
                document_id=f'doc_{serial:04d}', publication_ref=source_ref,
            )
            dialect = 'duckdb'
            heading = f'Section {page}: {domain.title()} {region.upper()} {cadence.title()} Review'
            surrounding = f'Summary table for {domain} {entity} figures across {region} sites in reporting cycle {serial}.'

        name = f'{domain}_{region}_{cadence}_{entity}_{serial:04d}'
        cols = tuple(
            ColumnCard(
                col,
                'DOUBLE' if idx >= 3 else 'VARCHAR',
                unit if idx == 3 else '',
                f'{domain} {entity} {col.replace("_", " ")}',
                (f'{region}_{serial % 97}', f'{cadence}_{serial % 53}') if idx < 3 else (f'{(serial % 89) + 1.5:.1f}',),
                f'0..{(serial % 500) + 100}' if idx >= 3 else f'distinct={(serial % 25) + 3}',
            )
            for idx, col in enumerate(col_names)
        )
        noise.append(TableCard(
            card_id=make_card_id(source_ref, name),
            source_ref=source_ref,
            name=name,
            caption=f'{cadence.title()} {domain.replace("_", " ")} {entity} metrics for {region.upper()} series {serial}.',
            origin=origin,
            columns=cols,
            row_count=500 + (serial * 13) % 50000,
            stats_summary=f'{500 + (serial * 13) % 50000:,} rows',
            surrounding_heading=heading,
            surrounding_text=surrounding,
            dialect=dialect,
        ).with_fingerprint())

    return [*targets, *noise], denied_decoys, cases


class ConceptSpaceEncoder:
    """Synthetic offline pipeline fixture fitted to the benchmark vocabulary.

    Do not treat recall numbers from this fixture as measured semantic model
    accuracy; it exists solely to exercise DX47 dense vector indexing, scoped
    cosine scoring, and RRF fusion offline in CI without external model weights.
    """

    def __init__(self, cases: list[ParaphraseCase], targets: list[TableCard], *, tier: str = 'static'):
        dim = 64
        self.profile = Profile(tier, f'offline-concept-{tier}/v1', dim)
        self.fingerprint = f'{tier}-offline-concept-fingerprint-000000000000000000000000000000'[:64]
        self._dim = dim
        self._concept_terms: list[tuple[int, tuple[str, ...]]] = []
        # Map domain synonyms to orthogonal concept axes (0..len(cases)-1).
        for axis, (case, card) in enumerate(zip(cases, targets[:len(cases)], strict=True)):
            # Combine query terms, card caption/name terms, and concept tags onto one semantic axis.
            vocab = {
                *(w.lower().strip('?.,:;()') for w in case.query.split() if len(w) > 3),
                *(w.lower().strip('?.,:;()') for w in card.caption.split() if len(w) > 3),
                *(t.lower() for t in case.concept_tags),
            }
            # Remove overly generic words that appear in many unrelated tables.
            vocab -= {
                'which', 'where', 'what', 'with', 'from', 'that', 'this', 'have', 'most',
                'each', 'their', 'table', 'tables', 'shows', 'find', 'show', 'list', 'across',
                'different', 'during', 'before', 'after', 'over', 'into', 'about', 'annual',
                'monthly', 'share', 'rate', 'rates', 'percentage', 'hours', 'minutes', 'days',
                'count', 'total', 'average', 'data', 'metric', 'metrics', 'summary', 'report',
            }
            self._concept_terms.append((axis % dim, tuple(sorted(vocab))))

    def start(self) -> None:
        return None

    def close(self) -> None:
        return None

    def encode(self, texts: list[str], fingerprint: str, timeout: float) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype='<f4')
        for row_idx, text in enumerate(texts):
            low = text.lower()
            for axis, vocab in self._concept_terms:
                hits = sum(1 for term in vocab if term in low)
                if hits:
                    out[row_idx, axis] += float(hits)
        return out


class ConceptCrossReranker:
    """Synthetic offline cross-encoder fixture for exercising reranking plumbing without ONNX weights."""

    def __init__(self, encoder: ConceptSpaceEncoder):
        self._encoder = encoder
        self.fingerprint = 'offline-reranker-00000000000000000000000000000000000000000000000'[:64]

    def start(self) -> None:
        return None

    def close(self) -> None:
        return None

    def score(self, query: str, texts: list[str], fingerprint: str | None = None, timeout: float = 2.0) -> np.ndarray:
        q = self._encoder.encode([query], self._encoder.fingerprint, timeout)[0]
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return np.zeros((len(texts),), dtype='<f4')
        q = q / q_norm
        m = self._encoder.encode(texts, self._encoder.fingerprint, timeout)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        m = m / np.where(norms > 0, norms, 1.0)
        q_words = {w.lower().strip('?.,:;()') for w in query.split() if len(w) > 3}
        lex = np.asarray([sum(1 for w in q_words if w in t.lower()) * 0.05 for t in texts], dtype='<f4')
        return (m @ q).astype('<f4') + lex


def evaluate_index(
    index: TableCardIndex,
    allowed_ids: list[str],
    denied_ids: set[str],
    cases: list[ParaphraseCase],
    *,
    limit: int = 10,
) -> dict:
    """Measure Recall@1, Recall@5, Recall@10, MRR@10, latency and zero denied leaks."""
    latencies: list[float] = []
    rankings: list[Ranking] = []
    by_kind: dict[str, list[Ranking]] = {}
    denied_leaks = 0
    strategies: set[str] = set()

    for case in cases:
        t0 = perf_counter()
        result = index.search(case.query, allowed_cards=allowed_ids, limit=limit)
        latencies.append((perf_counter() - t0) * 1000)
        strategies.add(result.strategy)
        for hit in result.hits:
            if hit.card.card_id in denied_ids:
                denied_leaks += 1
        rank = next((hit.rank for hit in result.hits if hit.card.card_id == case.target_card_id), None)
        entry = Ranking(rank, result.status != 'index_unavailable', len(result.hits))
        rankings.append(entry)
        by_kind.setdefault(case.kind, []).append(entry)

    neg_hits = sum(
        bool(index.search(q, allowed_cards=allowed_ids, limit=limit).hits)
        for q in _NEGATIVES
    )
    overall = retrieval_metrics(rankings)
    recall_at_1 = sum(1 for r in rankings if r.rank == 1) / len(rankings)
    recall_at_10 = sum(1 for r in rankings if r.rank is not None and r.rank <= 10) / len(rankings)
    p95_ms = quantiles(latencies, n=20, method='inclusive')[18] if len(latencies) >= 2 else latencies[0]
    return {
        'strategies': sorted(strategies),
        'queries': len(cases),
        'recall_at_1': round(recall_at_1, 4),
        'recall_at_5': round(overall['recall@5'], 4),
        'recall_at_10': round(recall_at_10, 4),
        'mrr_at_10': round(overall['MRR@10'], 4),
        'median_ms': round(median(latencies), 2),
        'p95_ms': round(p95_ms, 2),
        'denied_leaks': denied_leaks,
        'negatives_with_hits': neg_hits,
        'by_kind': {
            k: {
                'n': len(v),
                'recall_at_1': round(sum(1 for r in v if r.rank == 1) / len(v), 4),
                'recall_at_5': round(retrieval_metrics(v)['recall@5'], 4),
                'mrr_at_10': round(retrieval_metrics(v)['MRR@10'], 4),
            }
            for k, v in sorted(by_kind.items())
        },
    }


def measure_prompt_costs(cards: list[TableCard]) -> list[dict]:
    """Compare token cost of listing tables vs returning top-8 ``find_tables`` cards."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding('o200k_base')

        def tok(s: str) -> int:
            return len(enc.encode(s))
    except Exception:

        def tok(s: str) -> int:
            return max(1, len(s) // 4)

    tool_schema_tokens = 130
    top8_text = '\n'.join(format_table_card(c) for c in cards[:8])
    find_tables_tokens = tool_schema_tokens + tok(top8_text)

    rows = []
    for n in (5, 10, 15, 20, 25, 30, 50, 100, 500, 1000, len(cards)):
        subset = cards[:n]
        full_cards_tok = tok('\n'.join(format_table_card(c) for c in subset))
        names_only_tok = tok(', '.join(c.name for c in subset))
        rows.append({
            'tables': n,
            'full_listing_tokens': full_cards_tok,
            'names_only_tokens': names_only_tok,
            'find_tables_top8_tokens': find_tables_tokens,
        })
    return rows


def run_benchmark(
    total_tables: int = 5000,
    *,
    static_dir: Path | None = None,
    bge_dir: Path | None = None,
    reranker_dir: Path | None = None,
) -> dict:
    """Run the 5,000-table benchmark and return structured metrics."""
    authorized, denied, cases = build_synthetic_5000_project(total_tables)
    allowed_ids = [c.card_id for c in authorized]
    denied_ids = {c.card_id for c in denied}
    all_cards = [*authorized, *denied]

    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / 'tables.sqlite3'
        index = TableCardIndex(db_path)
        t0 = perf_counter()
        added, _ = index.upsert(all_cards)
        build_s = perf_counter() - t0
        assert added == len(all_cards)

        report: dict = {
            'total_authorized_tables': len(authorized),
            'denied_decoys': len(denied),
            'build_seconds': round(build_s, 3),
            'cards_per_second': round(len(all_cards) / max(build_s, 1e-6), 1),
            'prompt_costs': measure_prompt_costs(authorized),
            'tiers': {},
        }

        report['tiers']['fts5'] = evaluate_index(index, allowed_ids, denied_ids, cases)

        if static_dir is not None:
            for tier_name, model_dir in (('potion_static', static_dir), ('bge_small', bge_dir)):
                if model_dir is None:
                    continue
                reranker = LocalReranker(reranker_dir) if reranker_dir is not None else None
                tier = 'static' if tier_name == 'potion_static' else 'bge'
                semantic = SemanticIndex(LocalEncoder(model_dir, tier), reranker=reranker)
                index.semantic = semantic
                try:
                    t0 = perf_counter()
                    status = index.backfill_vectors()
                    backfill_s = perf_counter() - t0
                    assert status == 'ready', status
                    metrics = evaluate_index(index, allowed_ids, denied_ids, cases)
                    metrics['backfill_seconds'] = round(backfill_s, 3)
                    report['tiers'][tier_name] = metrics
                finally:
                    semantic.close()
                    index.semantic = None
        else:
            # Synthetic offline fixtures: exercises vector backfill, RRF fusion, and reranking plumbing only.
            encoder = ConceptSpaceEncoder(cases, authorized, tier='static')
            semantic = SemanticIndex(encoder, batch_size=64)
            index.semantic = semantic
            t0 = perf_counter()
            status = index.backfill_vectors()
            backfill_s = perf_counter() - t0
            assert status == 'ready', status
            hybrid_metrics = evaluate_index(index, allowed_ids, denied_ids, cases)
            hybrid_metrics['backfill_seconds'] = round(backfill_s, 3)
            hybrid_metrics['synthetic'] = True
            report['tiers']['synthetic_hybrid_pipeline'] = hybrid_metrics

            semantic.reranker = ConceptCrossReranker(encoder)
            rerank_metrics = evaluate_index(index, allowed_ids, denied_ids, cases)
            rerank_metrics['synthetic'] = True
            report['tiers']['synthetic_hybrid_rerank_pipeline'] = rerank_metrics
            index.semantic = None

        index.close()
    return report


if __name__ == '__main__':
    args = sys.argv[1:]
    static = Path(args[0]) if len(args) >= 1 else None
    bge = Path(args[1]) if len(args) >= 2 else None
    reranker = Path(args[2]) if len(args) >= 3 else None
    sys.stdout.write(json.dumps(run_benchmark(5000, static_dir=static, bge_dir=bge, reranker_dir=reranker), indent=2) + '\n')
