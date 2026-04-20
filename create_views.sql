-- ============================================================
-- ClickHouse Star Schema — Full Build Script (CORRECTED)
-- All table references use actual PeerDB names: datakf7_new.datakf7_new_<table>
-- Added FINAL + _peerdb_is_deleted = 0 to exclude soft-deleted rows
-- ============================================================

-- ============================================================
-- DIMENSION TABLE: dim_date
-- ============================================================
CREATE TABLE IF NOT EXISTS dim_date
(
    date_key                Int32,
    full_date               Date,
    day_of_week             UInt8,
    day_name                String,
    day_short_name          String,
    day_of_month            UInt8,
    day_of_year             UInt16,
    week_of_year            UInt8,
    month_number            UInt8,
    month_name              String,
    month_short_name        String,
    quarter                 UInt8,
    quarter_name            String,
    year                    UInt16,
    year_month              String,
    year_quarter            String,
    is_weekend              UInt8,
    is_weekday              UInt8,
    is_leap_year            UInt8,
    is_last_day_of_month    UInt8,
    days_in_month           UInt8,
    first_day_of_month      Date,
    last_day_of_month       Date,
    first_day_of_quarter    Date,
    first_day_of_year       Date
)
ENGINE = MergeTree()
ORDER BY date_key;

INSERT INTO dim_date
SELECT
    toInt32(toYYYYMMDD(d))                                                                                      AS date_key,
    d                                                                                                            AS full_date,
    toDayOfWeek(d)                                                                                              AS day_of_week,
    ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'][toDayOfWeek(d)]                     AS day_name,
    ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][toDayOfWeek(d)]                                                  AS day_short_name,
    toDayOfMonth(d)                                                                                             AS day_of_month,
    toDayOfYear(d)                                                                                              AS day_of_year,
    toWeek(d, 3)                                                                                                AS week_of_year,
    toMonth(d)                                                                                                  AS month_number,
    ['January','February','March','April','May','June',
     'July','August','September','October','November','December'][toMonth(d)]                                   AS month_name,
    ['Jan','Feb','Mar','Apr','May','Jun',
     'Jul','Aug','Sep','Oct','Nov','Dec'][toMonth(d)]                                                           AS month_short_name,
    toQuarter(d)                                                                                                AS quarter,
    concat('Q', toString(toQuarter(d)))                                                                         AS quarter_name,
    toYear(d)                                                                                                   AS year,
    formatDateTime(d, '%Y-%m')                                                                                  AS year_month,
    concat(toString(toYear(d)), '-Q', toString(toQuarter(d)))                                                   AS year_quarter,
    if(toDayOfWeek(d) IN (6, 7), toUInt8(1), toUInt8(0))                                                      AS is_weekend,
    if(toDayOfWeek(d) NOT IN (6, 7), toUInt8(1), toUInt8(0))                                                  AS is_weekday,
    if(toYear(d) % 400 = 0 OR (toYear(d) % 4 = 0 AND toYear(d) % 100 != 0), toUInt8(1), toUInt8(0))          AS is_leap_year,
    if(toMonth(addDays(d, 1)) != toMonth(d), toUInt8(1), toUInt8(0))                                          AS is_last_day_of_month,
    toDayOfMonth(toLastDayOfMonth(d))                                                                           AS days_in_month,
    toStartOfMonth(d)                                                                                           AS first_day_of_month,
    toLastDayOfMonth(d)                                                                                         AS last_day_of_month,
    toStartOfQuarter(d)                                                                                         AS first_day_of_quarter,
    toStartOfYear(d)                                                                                            AS first_day_of_year
FROM (
    SELECT toDate('2000-01-01') + toUInt32(number) AS d
    FROM numbers(36525)
);

-- ============================================================
-- DIMENSION: dim_user
-- ============================================================
CREATE OR REPLACE VIEW dim_user AS
SELECT
    u.id                        AS user_id,
    u.firstname                 AS first_name,
    u.lastname                  AS last_name,
    u.email                     AS email,
    u.telephone                 AS phone,
    u.adresse                   AS address,
    u.role                      AS role,
    multiIf(a.id IS NOT NULL,  'admin',
            e.id IS NOT NULL,  'employee',
            m.id IS NOT NULL,  'manager',
            r.id IS NOT NULL,  'responsible',
            c.id IS NOT NULL,  'client',
            p.id IS NOT NULL,  'provider',
            t.id IS NOT NULL,  'transporter',
            'user')             AS user_type
FROM datakf7_new.datakf7_new_utilisateur AS u FINAL
LEFT JOIN datakf7_new.datakf7_new_admin       AS a FINAL ON a.id = u.id AND a._peerdb_is_deleted = 0
LEFT JOIN datakf7_new.datakf7_new_employer    AS e FINAL ON e.id = u.id AND e._peerdb_is_deleted = 0
LEFT JOIN datakf7_new.datakf7_new_manager     AS m FINAL ON m.id = u.id AND m._peerdb_is_deleted = 0
LEFT JOIN datakf7_new.datakf7_new_responsable AS r FINAL ON r.id = u.id AND r._peerdb_is_deleted = 0
LEFT JOIN datakf7_new.datakf7_new_client      AS c FINAL ON c.id = u.id AND c._peerdb_is_deleted = 0
LEFT JOIN datakf7_new.datakf7_new_provider    AS p FINAL ON p.id = u.id AND p._peerdb_is_deleted = 0
LEFT JOIN datakf7_new.datakf7_new_transpoteur AS t FINAL ON t.id = u.id AND t._peerdb_is_deleted = 0
WHERE u._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_client
-- ============================================================
CREATE OR REPLACE VIEW dim_client AS
SELECT
    c.id                        AS client_id,
    u.firstname                 AS first_name,
    u.lastname                  AS last_name,
    u.email                     AS email,
    u.telephone                 AS phone,
    u.adresse                   AS address,
    c.nom_societe_client        AS company_name,
    c.adresse_societe_client    AS company_address,
    c.matricule_fiscale         AS tax_number,
    c.code_client               AS client_code,
    c.type_client               AS client_type,
    c.solde_client              AS client_balance
FROM datakf7_new.datakf7_new_client AS c FINAL
LEFT JOIN datakf7_new.datakf7_new_utilisateur AS u FINAL ON u.id = c.id AND u._peerdb_is_deleted = 0
WHERE c._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_provider
-- ============================================================
CREATE OR REPLACE VIEW dim_provider AS
SELECT
    p.id                        AS provider_id,
    u.firstname                 AS first_name,
    u.lastname                  AS last_name,
    u.email                     AS email,
    p.nom_societe               AS company_name,
    p.adresse_societe           AS company_address,
    p.email_societe             AS company_email,
    toString(p.telephone_societe) AS company_phone,
    p.matricule_fiscale         AS tax_number
FROM datakf7_new.datakf7_new_provider AS p FINAL
LEFT JOIN datakf7_new.datakf7_new_utilisateur AS u FINAL ON u.id = p.id AND u._peerdb_is_deleted = 0
WHERE p._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_transporter
-- ============================================================
CREATE OR REPLACE VIEW dim_transporter AS
SELECT
    t.id                        AS transporter_id,
    u.firstname                 AS first_name,
    u.lastname                  AS last_name,
    u.email                     AS email,
    u.telephone                 AS phone,
    t.immatriculev              AS vehicle_registration
FROM datakf7_new.datakf7_new_transpoteur AS t FINAL
LEFT JOIN datakf7_new.datakf7_new_utilisateur AS u FINAL ON u.id = t.id AND u._peerdb_is_deleted = 0
WHERE t._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_employee
-- ============================================================
CREATE OR REPLACE VIEW dim_employee AS
SELECT
    e.id                        AS employee_id,
    u.firstname                 AS first_name,
    u.lastname                  AS last_name,
    u.email                     AS email,
    u.telephone                 AS phone,
    e.tache_employer            AS job_task,
    e.type_employer             AS employee_type
FROM datakf7_new.datakf7_new_employer AS e FINAL
LEFT JOIN datakf7_new.datakf7_new_utilisateur AS u FINAL ON u.id = e.id AND u._peerdb_is_deleted = 0
WHERE e._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_manager
-- ============================================================
CREATE OR REPLACE VIEW dim_manager AS
SELECT
    m.id                        AS manager_id,
    u.firstname                 AS first_name,
    u.lastname                  AS last_name,
    u.email                     AS email,
    u.telephone                 AS phone,
    m.attribut_manager          AS manager_attribute
FROM datakf7_new.datakf7_new_manager AS m FINAL
LEFT JOIN datakf7_new.datakf7_new_utilisateur AS u FINAL ON u.id = m.id AND u._peerdb_is_deleted = 0
WHERE m._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_responsible
-- ============================================================
CREATE OR REPLACE VIEW dim_responsible AS
SELECT
    r.id                        AS responsible_id,
    u.firstname                 AS first_name,
    u.lastname                  AS last_name,
    u.email                     AS email,
    u.telephone                 AS phone,
    r.responsable_depot_no      AS depot_number
FROM datakf7_new.datakf7_new_responsable AS r FINAL
LEFT JOIN datakf7_new.datakf7_new_utilisateur AS u FINAL ON u.id = r.id AND u._peerdb_is_deleted = 0
WHERE r._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_product_category
-- ============================================================
CREATE OR REPLACE VIEW dim_product_category AS
SELECT
    id              AS product_category_id,
    nom             AS category_name,
    description     AS description,
    unite           AS unit,
    is_showing      AS is_visible
FROM datakf7_new.datakf7_new_article FINAL
WHERE _peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_product
-- ============================================================
CREATE OR REPLACE VIEW dim_product AS
SELECT
    pr.id                           AS product_id,
    pr.article_id                   AS product_category_id,
    pr.nom                          AS product_name,
    pr.description                  AS description,
    pr.ugs                          AS sku,
    pr.dataqr                       AS qr_data,
    pr.type_vente                   AS sale_type,
    pr.prix_unitaire                AS unit_price,
    pr.prix_gros                    AS wholesale_price,
    pr.taxe                         AS tax_rate,
    pr.remise                       AS discount,
    pr.gain_unitaire                AS unit_margin,
    pr.gain_gros                    AS wholesale_margin,
    pr.gain_percentage              AS margin_is_percentage,
    pr.gain_percentage_gros         AS wholesale_margin_is_percentage,
    pr.min_quantite_gros            AS min_wholesale_quantity,
    pr.qantite                      AS quantity,
    pr.levelstock                   AS stock_level,
    pr.illimite                     AS unlimited_stock,
    pr.is_label                     AS is_label,
    pr.labelplu                     AS plu_label,
    pr.date_fabrication             AS manufacturing_date,
    pr.date_expiration              AS expiration_date,
    pr.sort_order                   AS sort_order,
    pr.merged_into_product_id       AS merged_into_product_id,
    pr.created_at                   AS created_at,
    pc.nom                          AS category_name,
    pc.unite                        AS category_unit,
    pc.description                  AS category_description
FROM datakf7_new.datakf7_new_produit AS pr FINAL
LEFT JOIN datakf7_new.datakf7_new_article AS pc FINAL ON pc.id = pr.article_id AND pc._peerdb_is_deleted = 0
WHERE pr._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_depot
-- ============================================================
CREATE OR REPLACE VIEW dim_depot AS
SELECT
    d.id                        AS depot_id,
    d.nom                       AS depot_name,
    d.adresse                   AS address,
    d.description               AS description,
    toString(d.tel)             AS phone,
    d.capitale                  AS capital,
    d.created_at                AS created_at,
    d.responsable_id            AS responsible_id,
    u.firstname                 AS responsible_first_name,
    u.lastname                  AS responsible_last_name
FROM datakf7_new.datakf7_new_depot AS d FINAL
LEFT JOIN datakf7_new.datakf7_new_responsable AS r FINAL ON r.id = d.responsable_id AND r._peerdb_is_deleted = 0
LEFT JOIN datakf7_new.datakf7_new_utilisateur AS u FINAL ON u.id = r.id AND u._peerdb_is_deleted = 0
WHERE d._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_currency
-- ============================================================
CREATE OR REPLACE VIEW dim_currency AS
SELECT
    id              AS currency_id,
    nom             AS currency_code,
    symbole         AS currency_symbol,
    taux_change     AS exchange_rate
FROM datakf7_new.datakf7_new_devise FINAL
WHERE _peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_service
-- ============================================================
CREATE OR REPLACE VIEW dim_service AS
SELECT
    id                          AS service_id,
    nom_service_comp            AS service_name,
    description_service_comp    AS description,
    cout_service                AS service_cost,
    taxe                        AS tax_rate,
    etat_service                AS is_active,
    out_service                 AS is_external,
    date_debut_service          AS start_date,
    date_fin_service            AS end_date
FROM datakf7_new.datakf7_new_service FINAL
WHERE _peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_contract_type
-- ============================================================
CREATE OR REPLACE VIEW dim_contract_type AS
SELECT
    id                  AS contract_type_id,
    nom_contrat         AS contract_name,
    description         AS description,
    conditions          AS conditions,
    type_salaire        AS salary_type,
    salaire_base        AS base_salary,
    prime               AS bonus,
    devise              AS currency,
    duree_max           AS max_duration_months,
    periode_essai       AS probation_period_days,
    heures_semaine      AS weekly_hours,
    conges_payes        AS paid_leave_days,
    renouvelable        AS is_renewable,
    age_min             AS min_age,
    age_max             AS max_age,
    lieu_travail        AS work_location,
    statut_contrat      AS contract_status,
    date_creation       AS created_date
FROM datakf7_new.datakf7_new_type_contrat FINAL
WHERE _peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_shift
-- ============================================================
CREATE OR REPLACE VIEW dim_shift AS
SELECT
    id                              AS shift_id,
    name                            AS shift_name,
    shift_type                      AS shift_type,
    timetable_type                  AS timetable_type,
    start_time                      AS start_time,
    end_time                        AS end_time,
    break_start                     AS break_start,
    break_end                       AS break_end,
    required_work_minutes           AS required_work_minutes,
    late_allowable_minutes          AS late_allowable_minutes,
    early_leave_allowable_minutes   AS early_leave_allowable_minutes,
    early_in_minutes                AS early_in_minutes,
    late_out_minutes                AS late_out_minutes,
    valid_check_in_from             AS valid_check_in_from,
    valid_check_in_to               AS valid_check_in_to,
    valid_check_out_from            AS valid_check_out_from,
    valid_check_out_to              AS valid_check_out_to
FROM datakf7_new.datakf7_new_shift FINAL
WHERE _peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_role
-- ============================================================
CREATE OR REPLACE VIEW dim_role AS
SELECT
    id      AS role_id,
    name    AS role_name
FROM datakf7_new.datakf7_new_role FINAL
WHERE _peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_company_info
-- ============================================================
CREATE OR REPLACE VIEW dim_company_info AS
SELECT
    si.id                       AS company_id,
    si.nom                      AS company_name,
    si.adresse                  AS address,
    si.telephone                AS phone,
    si.numero_fiscal            AS tax_number,
    si.date_creation            AS creation_date,
    si.pays                     AS country,
    si.type_societe             AS company_type,
    si.devise_base_id           AS base_currency_id,
    dev.nom                     AS base_currency_code,
    dev.symbole                 AS base_currency_symbol,
    dev.taux_change             AS base_exchange_rate
FROM datakf7_new.datakf7_new_info_societe AS si FINAL
LEFT JOIN datakf7_new.datakf7_new_devise AS dev FINAL ON dev.id = si.devise_base_id AND dev._peerdb_is_deleted = 0
WHERE si._peerdb_is_deleted = 0;

-- ============================================================
-- DIMENSION: dim_permission
-- ============================================================
CREATE OR REPLACE VIEW dim_permission AS
SELECT
    p.id            AS permission_id,
    p.api           AS api_path,
    p.table_name    AS table_name,
    p.user_id       AS user_id,
    u.firstname     AS user_first_name,
    u.lastname      AS user_last_name,
    u.role          AS user_role
FROM datakf7_new.datakf7_new_permission AS p FINAL
LEFT JOIN datakf7_new.datakf7_new_utilisateur AS u FINAL ON u.id = p.user_id AND u._peerdb_is_deleted = 0
WHERE p._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_sale
-- ============================================================
CREATE OR REPLACE VIEW fact_sale AS
SELECT
    v.id                                                AS sale_id,
    v.dtype                                             AS sale_type,
    v.date_vente                                        AS sale_datetime,
    toInt32(toYYYYMMDD(toDate(v.date_vente)))           AS sale_date_key,
    v.paye                                              AS is_paid,
    v.total                                             AS total,
    v.reglement                                         AS amount_settled,
    v.frais                                             AS fees,
    v.client_id                                         AS client_id,
    v.employer_id                                       AS employee_id,
    v.date_vente_source                                 AS source_sale_datetime,
    toInt32(toYYYYMMDD(toDate(v.date_vente_source)))    AS source_sale_date_key,
    v.vente_source_employer                             AS source_employee_id
FROM datakf7_new.datakf7_new_vente AS v FINAL
WHERE v._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_sale_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_sale_lines AS
SELECT
    lv.id                                               AS sale_line_id,
    lv.id_vente                                         AS sale_id,
    lv.id_produit                                       AS product_id,
    lv.qtyv                                             AS quantity,
    lv.qty_par_unite                                    AS qty_per_unit,
    lv.prix_unitaire                                    AS unit_price,
    lv.prix_vente                                       AS selling_price,
    lv.remise_ligne_vente                               AS line_discount,
    lv.taxe_ligne_vente                                 AS line_tax,
    lv.type_vente                                       AS sale_type,
    lv.created_at                                       AS created_at,
    toInt32(toYYYYMMDD(toDate(lv.created_at)))          AS created_date_key
FROM datakf7_new.datakf7_new_lignevente AS lv FINAL
WHERE lv._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_invoice
-- ============================================================
CREATE OR REPLACE VIEW fact_invoice AS
SELECT
    f.id                                                AS invoice_id,
    f.dtype                                             AS invoice_type,
    f.date                                              AS invoice_date,
    toInt32(toYYYYMMDD(toDate(f.date)))                 AS invoice_date_key,
    f.creation_date                                     AS created_at,
    toInt32(toYYYYMMDD(toDate(f.creation_date)))        AS created_date_key,
    f.reference                                         AS reference,
    f.paye                                              AS is_paid,
    f.montant                                           AS total_amount,
    f.montant_taxe                                      AS tax_amount,
    f.reglement                                         AS amount_settled,
    f.timbre                                            AS stamp_fee,
    f.description                                       AS description,
    f.ref_type                                          AS ref_type,
    f.id_ref                                            AS ref_id,
    f.client_id                                         AS client_id,
    f.provider_id                                       AS provider_id,
    f.transporteur_id                                   AS transporter_id
FROM datakf7_new.datakf7_new_facture AS f FINAL
WHERE f._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_invoice_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_invoice_lines AS
SELECT
    lf.id                                               AS invoice_line_id,
    flf.facture_id                                      AS invoice_id,
    lf.produit_id                                       AS product_id,
    lf.depot_id                                         AS depot_id,
    lf.devise_id                                        AS currency_id,
    lf.quantite                                         AS quantity,
    lf.prix_unitaire                                    AS unit_price,
    lf.prix_achat                                       AS purchase_price,
    lf.prix_vente                                       AS selling_price,
    lf.prix_transport                                   AS transport_price,
    lf.montant_total                                    AS line_total,
    lf.remise_ligne_facture                             AS line_discount,
    lf.remise_percentage                                AS discount_is_percentage,
    lf.taxe_ligne_facture                               AS line_tax,
    lf.type_calcule                                     AS calculation_type,
    lf.type_vente                                       AS sale_type,
    lf.id_historique                                    AS history_id,
    lf.vente_tracking_id                                AS sale_tracking_id,
    lf.created_at                                       AS created_at,
    toInt32(toYYYYMMDD(toDate(lf.created_at)))          AS created_date_key
FROM datakf7_new.datakf7_new_lignefacture AS lf FINAL
JOIN datakf7_new.datakf7_new_facture_lignes_facture AS flf FINAL
    ON flf.lignes_facture_id = lf.id AND flf._peerdb_is_deleted = 0
WHERE lf._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_purchase_order
-- ============================================================
CREATE OR REPLACE VIEW fact_purchase_order AS
SELECT
    bc.id                                                           AS order_id,
    bc.reference                                                    AS reference,
    bc.date                                                         AS order_date,
    toInt32(toYYYYMMDD(toDate(bc.date)))                            AS order_date_key,
    bc.date_livraison_prevue                                        AS expected_delivery_date,
    toInt32(toYYYYMMDD(toDate(bc.date_livraison_prevue)))           AS expected_delivery_date_key,
    bc.statut_commande                                              AS order_status,
    bc.montant_total                                                AS total_amount,
    bc.adresse_livraison                                            AS delivery_address,
    bc.provider_id                                                  AS provider_id,
    bc.created_at                                                   AS created_at,
    toInt32(toYYYYMMDD(toDate(bc.created_at)))                      AS created_date_key
FROM datakf7_new.datakf7_new_bondecommande AS bc FINAL
WHERE bc._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_purchase_order_lines
-- Note: marge_unitaire, marge_gros, min_quantite_gros, qty_paquet_unite
--       are not present in ligne_bande_commande; removed from view.
-- ============================================================
CREATE OR REPLACE VIEW fact_purchase_order_lines AS
SELECT
    lbc.id                                              AS order_line_id,
    jt.bon_de_commande_id                               AS order_id,
    lbc.id_produitbandecommande                         AS order_product_id,
    lbc.devise_id                                       AS currency_id,
    lbc.quantite                                        AS quantity,
    lbc.prix_unitaire                                   AS unit_price,
    lbc.prix_vente                                      AS selling_price,
    lbc.montant_total                                   AS line_total,
    lbc.remise_ligne_bon_de_commande                    AS line_discount,
    lbc.remise_percentage                               AS discount_is_percentage,
    lbc.taxe_ligne_bon_de_commande                      AS line_tax,
    lbc.type_vente                                      AS sale_type,
    lbc.created_at                                      AS created_at,
    toInt32(toYYYYMMDD(toDate(lbc.created_at)))         AS created_date_key
FROM datakf7_new.datakf7_new_ligne_bande_commande AS lbc FINAL
JOIN datakf7_new.datakf7_new_bondecommande_ligne_bon_de_commandes AS jt FINAL
    ON jt.ligne_bon_de_commandes_id = lbc.id AND jt._peerdb_is_deleted = 0
WHERE lbc._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_delivery
-- ============================================================
CREATE OR REPLACE VIEW fact_delivery AS
SELECT
    bl.id                                               AS delivery_id,
    bl.reference                                        AS reference,
    bl.date_livraison                                   AS delivery_date,
    toInt32(toYYYYMMDD(toDate(bl.date_livraison)))      AS delivery_date_key,
    bl.bon_de_commande_id                               AS source_order_id,
    bl.bondecommande_id                                 AS purchase_order_id,
    bl.adresse_livraison                                AS delivery_address,
    bl.total                                            AS total_amount,
    bl.frais_transport                                  AS transport_fees,
    bl.paye                                             AS is_paid,
    bl.paye_transporteur                                AS transporter_paid,
    bl.converted_to_facture                             AS converted_to_invoice,
    bl.reglement                                        AS amount_settled,
    bl.is_transporttnd                                  AS transport_in_tnd,
    bl.provider_id                                      AS provider_id,
    bl.transporteur_id                                  AS transporter_id,
    bl.created_at                                       AS created_at,
    toInt32(toYYYYMMDD(toDate(bl.created_at)))          AS created_date_key
FROM datakf7_new.datakf7_new_bondelivraison AS bl FINAL
WHERE bl._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_delivery_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_delivery_lines AS
SELECT
    lbl.id                              AS delivery_line_id,
    jt.bon_de_livraison_id              AS delivery_id,
    lbc.id_produitbandecommande         AS order_product_id,
    lbc.devise_id                       AS currency_id,
    lbl.quantite_recue                  AS quantity_received,
    lbc.quantite                        AS quantity_ordered,
    lbl.prix_transport                  AS line_transport_price,
    lbl.type_calcule                    AS calculation_type,
    lbl.is_transport_in_other_currency  AS transport_in_other_currency,
    lbc.prix_unitaire                   AS unit_price,
    lbc.prix_vente                      AS selling_price,
    lbc.montant_total                   AS line_total,
    lbc.remise_ligne_bon_de_commande    AS line_discount,
    lbc.taxe_ligne_bon_de_commande      AS line_tax,
    lbc.type_vente                      AS sale_type
FROM datakf7_new.datakf7_new_ligne_bonde_livraison AS lbl FINAL
JOIN datakf7_new.datakf7_new_ligne_bande_commande AS lbc FINAL
    ON lbc.id = lbl.id AND lbc._peerdb_is_deleted = 0
JOIN datakf7_new.datakf7_new_bondelivraison_ligne_bon_de_livraisons AS jt FINAL
    ON jt.ligne_bon_de_livraisons_id = lbl.id AND jt._peerdb_is_deleted = 0
WHERE lbl._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_service_request_inbound
-- ============================================================
CREATE OR REPLACE VIEW fact_service_request_inbound AS
SELECT
    dse.id                                                              AS service_request_id,
    dse.reference                                                       AS reference,
    dse.status                                                          AS status,
    dse.date_creation                                                   AS created_at,
    toInt32(toYYYYMMDD(toDate(dse.date_creation)))                      AS created_date_key,
    dse.date_estimee_fin                                                AS estimated_end_date,
    toInt32(toYYYYMMDD(toDate(dse.date_estimee_fin)))                   AS estimated_end_date_key,
    dse.date_validation_ou_sortie                                       AS validation_date,
    toInt32(toYYYYMMDD(toDate(dse.date_validation_ou_sortie)))          AS validation_date_key,
    dse.date_paiement                                                   AS payment_date,
    toInt32(toYYYYMMDD(toDate(dse.date_paiement)))                      AS payment_date_key,
    dse.nom_panne                                                       AS failure_name,
    dse.description_panne                                               AS failure_description,
    dse.prix_total                                                      AS total_price,
    dse.total_cout_service                                              AS total_service_cost,
    dse.total_produits                                                  AS total_products_cost,
    dse.prix_supplimentaire                                             AS extra_price,
    dse.descriptionprix_supplimentaire                                  AS extra_price_description,
    dse.avance                                                          AS advance_payment,
    dse.timbre                                                          AS stamp_fee,
    dse.paiement                                                        AS is_paid,
    dse.client_id                                                       AS client_id,
    dse.employer_id                                                     AS employee_id
FROM datakf7_new.datakf7_new_demande_service_entree AS dse FINAL
WHERE dse._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_service_request_inbound_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_service_request_inbound_lines AS
SELECT
    ls.id                                               AS service_line_id,
    ls.id_demande_serv                                  AS service_request_id,
    ls.id_service                                       AS service_id,
    ls.qty                                              AS quantity,
    ls.prix_vente                                       AS selling_price,
    ls.cout_service                                     AS service_cost,
    ls.remise_ligne_service                             AS line_discount,
    ls.taxe_ligne_service                               AS line_tax,
    ls.created_at                                       AS created_at,
    toInt32(toYYYYMMDD(toDate(ls.created_at)))          AS created_date_key
FROM datakf7_new.datakf7_new_ligneservice AS ls FINAL
JOIN datakf7_new.datakf7_new_demande_service_entree AS dse FINAL
    ON dse.id = ls.id_demande_serv AND dse._peerdb_is_deleted = 0
WHERE ls._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_service_request_outbound
-- ============================================================
CREATE OR REPLACE VIEW fact_service_request_outbound AS
SELECT
    dss.id                                                              AS service_request_id,
    dss.reference                                                       AS reference,
    dss.status                                                          AS status,
    dss.date_creation                                                   AS created_at,
    toInt32(toYYYYMMDD(toDate(dss.date_creation)))                      AS created_date_key,
    dss.date_estimee_fin                                                AS estimated_end_date,
    toInt32(toYYYYMMDD(toDate(dss.date_estimee_fin)))                   AS estimated_end_date_key,
    dss.date_validation_ou_sortie                                       AS validation_date,
    toInt32(toYYYYMMDD(toDate(dss.date_validation_ou_sortie)))          AS validation_date_key,
    dss.date_paiement                                                   AS payment_date,
    toInt32(toYYYYMMDD(toDate(dss.date_paiement)))                      AS payment_date_key,
    dss.nom_panne                                                       AS failure_name,
    dss.description_panne                                               AS failure_description,
    dss.prix_total                                                      AS total_price,
    dss.total_cout_service                                              AS total_service_cost,
    dss.total_produits                                                  AS total_products_cost,
    dss.prix_supplimentaire                                             AS extra_price,
    dss.descriptionprix_supplimentaire                                  AS extra_price_description,
    dss.avance                                                          AS advance_payment,
    dss.timbre                                                          AS stamp_fee,
    dss.paiement                                                        AS is_paid,
    dss.client_id                                                       AS client_id,
    dss.employer_id                                                     AS employee_id
FROM datakf7_new.datakf7_new_demande_service_sortie AS dss FINAL
WHERE dss._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_service_request_outbound_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_service_request_outbound_lines AS
SELECT
    ls.id                                               AS service_line_id,
    ls.id_demande_serv                                  AS service_request_id,
    ls.id_service                                       AS service_id,
    ls.qty                                              AS quantity,
    ls.prix_vente                                       AS selling_price,
    ls.cout_service                                     AS service_cost,
    ls.remise_ligne_service                             AS line_discount,
    ls.taxe_ligne_service                               AS line_tax,
    ls.created_at                                       AS created_at,
    toInt32(toYYYYMMDD(toDate(ls.created_at)))          AS created_date_key
FROM datakf7_new.datakf7_new_ligneservice AS ls FINAL
JOIN datakf7_new.datakf7_new_demande_service_sortie AS dss FINAL
    ON dss.id = ls.id_demande_serv AND dss._peerdb_is_deleted = 0
WHERE ls._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_stock_movement
-- ============================================================
CREATE OR REPLACE VIEW fact_stock_movement AS
SELECT
    ms.id                                                   AS movement_id,
    ms.reference                                            AS reference,
    ms.date_transfert                                       AS transfer_date,
    toInt32(toYYYYMMDD(toDate(ms.date_transfert)))          AS transfer_date_key,
    ms.source_depot_id                                      AS source_depot_id,
    ms.destination_depot_id                                 AS destination_depot_id,
    ms.user_id                                              AS user_id
FROM datakf7_new.datakf7_new_mvt_stock AS ms FINAL
WHERE ms._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_stock_movement_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_stock_movement_lines AS
SELECT
    ldt.id                      AS transfer_line_id,
    ldt.mvt_stock_id            AS movement_id,
    ldt.produit_id              AS product_id,
    ldt.quantite_transfert      AS quantity_transferred
FROM datakf7_new.datakf7_new_list_of_data_transfert AS ldt FINAL
WHERE ldt._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_stock_movement_history
-- ============================================================
CREATE OR REPLACE VIEW fact_stock_movement_history AS
SELECT
    hms.id                                                      AS history_id,
    hms.mvt_stock_id                                            AS movement_id,
    hms.date_creation                                           AS created_at,
    toInt32(toYYYYMMDD(toDate(hms.date_creation)))              AS created_date_key,
    hms.date_transfert                                          AS transfer_date,
    toInt32(toYYYYMMDD(toDate(hms.date_transfert)))             AS transfer_date_key,
    hms.source_depot_id                                         AS source_depot_id,
    hms.destination_depot_id                                    AS destination_depot_id,
    hms.user_id                                                 AS user_id
FROM datakf7_new.datakf7_new_historique_mvt_stock AS hms FINAL
WHERE hms._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_stock_movement_history_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_stock_movement_history_lines AS
SELECT
    ldth.id                         AS history_line_id,
    ldth.historique_mvt_stock_id    AS history_id,
    ldth.produit_id                 AS product_id,
    ldth.quantite_transfert         AS quantity_transferred
FROM datakf7_new.datakf7_new_list_of_data_transfert_historique AS ldth FINAL
WHERE ldth._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_inventory
-- ============================================================
CREATE OR REPLACE VIEW fact_inventory AS
SELECT
    inv.id                                              AS inventory_id,
    inv.ref                                             AS reference,
    inv.title                                           AS title,
    inv.type                                            AS inventory_type,
    inv.status                                          AS status,
    inv.date_debut                                      AS start_date,
    toInt32(toYYYYMMDD(toDate(inv.date_debut)))         AS start_date_key,
    inv.date_fin                                        AS end_date,
    toInt32(toYYYYMMDD(toDate(inv.date_fin)))           AS end_date_key,
    inv.responsable_id                                  AS responsible_id,
    inv.created_at                                      AS created_at,
    toInt32(toYYYYMMDD(toDate(inv.created_at)))         AS created_date_key
FROM datakf7_new.datakf7_new_inventaire AS inv FINAL
WHERE inv._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_inventory_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_inventory_lines AS
SELECT
    lip.id                      AS inventory_line_id,
    ti.inventaire_id            AS inventory_id,
    ti.id                       AS inventory_table_id,
    ti.depot_id                 AS depot_id,
    lip.produit_id              AS product_id,
    lip.quantite_reelle         AS real_quantity,
    lip.difference              AS quantity_difference,
    lip.status                  AS line_status
FROM datakf7_new.datakf7_new_ligne_inventaire_produit AS lip FINAL
JOIN datakf7_new.datakf7_new_table_inventaire AS ti FINAL
    ON ti.id = lip.table_inventaire_id AND ti._peerdb_is_deleted = 0
WHERE lip._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_product_report
-- ============================================================
CREATE OR REPLACE VIEW fact_product_report AS
SELECT
    rp.id                                                               AS report_id,
    rp.reference                                                        AS reference,
    rp.titre                                                            AS title,
    rp.description                                                      AS description,
    rp.status                                                           AS status,
    rp.creation_date                                                    AS report_date,
    toInt32(toYYYYMMDD(toDate(rp.creation_date)))                       AS report_date_key,
    rp.created_at                                                       AS created_at,
    toInt32(toYYYYMMDD(toDate(rp.created_at)))                          AS created_date_key,
    rp.client_id                                                        AS client_id,
    rp.user_id                                                          AS user_id,
    rp.resultat_report_id                                               AS result_id,
    rr.commentaire                                                      AS result_comment,
    rr.date_validation                                                  AS result_validation_date,
    toInt32(toYYYYMMDD(toDate(rr.date_validation)))                     AS result_validation_date_key,
    rr.examinateur_id                                                   AS examiner_id
FROM datakf7_new.datakf7_new_report AS rp FINAL
LEFT JOIN datakf7_new.datakf7_new_resultat_report AS rr FINAL
    ON rr.id = rp.resultat_report_id AND rr._peerdb_is_deleted = 0
WHERE rp._peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_product_report_lines
-- Note: column is `descision` in source table (not `descicion`)
-- ============================================================
CREATE OR REPLACE VIEW fact_product_report_lines AS
SELECT
    lpr.id                      AS report_line_id,
    lpr.report_id               AS report_id,
    lpr.product_id              AS product_id,
    lpr.defect_type             AS defect_type,
    lpr.defect_date             AS defect_date,
    toInt32(toYYYYMMDD(toDate(lpr.defect_date)))  AS defect_date_key,
    lpr.description             AS defect_description,
    lpr.location                AS defect_location,
    lpr.descision               AS initial_decision,
    lpr.quantite                AS quantity,
    df.id                       AS final_decision_id,
    df.action                   AS final_action,
    df.date_decision            AS decision_date,
    toInt32(toYYYYMMDD(toDate(df.date_decision))) AS decision_date_key,
    df.id_depot                 AS decision_depot_id,
    df.quantite                 AS decision_quantity,
    df.remise                   AS discount,
    df.reference                AS decision_reference,
    df.remarque                 AS remarks,
    df.produit_remise_id        AS replacement_product_id
FROM datakf7_new.datakf7_new_line_product_reported AS lpr FINAL
LEFT JOIN datakf7_new.datakf7_new_decision_finale AS df FINAL
    ON df.line_id = lpr.id AND df._peerdb_is_deleted = 0
WHERE lpr._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_contract
-- ============================================================
CREATE OR REPLACE VIEW fact_contract AS
SELECT
    ct.id                                               AS contract_id,
    ct.date_debut                                       AS start_date,
    toInt32(toYYYYMMDD(toDate(ct.date_debut)))          AS start_date_key,
    ct.date_fin                                         AS end_date,
    toInt32(toYYYYMMDD(toDate(ct.date_fin)))            AS end_date_key,
    ct.salaire                                          AS salary,
    ct.statut                                           AS status,
    ct.employer_id                                      AS employee_id,
    ct.manager_id                                       AS manager_id,
    ct.responsable_id                                   AS responsible_id,
    ct.type_contrat_id                                  AS contract_type_id
FROM datakf7_new.datakf7_new_contrat AS ct FINAL
WHERE ct._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_advance_payment
-- ============================================================
CREATE OR REPLACE VIEW fact_advance_payment AS
SELECT
    av.id                                               AS advance_id,
    av.date_demande                                     AS request_date,
    toInt32(toYYYYMMDD(toDate(av.date_demande)))        AS request_date_key,
    av.montant                                          AS amount,
    av.motif                                            AS reason,
    av.contrat_id                                       AS contract_id
FROM datakf7_new.datakf7_new_avance AS av FINAL
WHERE av._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_leave_request
-- ============================================================
CREATE OR REPLACE VIEW fact_leave_request AS
SELECT
    cg.id                                               AS leave_id,
    cg.type                                             AS leave_type,
    cg.statut                                           AS status,
    cg.date_debut                                       AS start_date,
    toInt32(toYYYYMMDD(toDate(cg.date_debut)))          AS start_date_key,
    cg.date_fin                                         AS end_date,
    toInt32(toYYYYMMDD(toDate(cg.date_fin)))            AS end_date_key,
    cg.contrat_id                                       AS contract_id,
    dateDiff('day', cg.date_debut, cg.date_fin)         AS duration_days
FROM datakf7_new.datakf7_new_conge AS cg FINAL
WHERE cg._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_salary_reimbursement
-- ============================================================
CREATE OR REPLACE VIEW fact_salary_reimbursement AS
SELECT
    rs.id                                                       AS reimbursement_id,
    rs.date_remboursement                                       AS reimbursement_date,
    toInt32(toYYYYMMDD(toDate(rs.date_remboursement)))          AS reimbursement_date_key,
    rs.montant_remboursement                                    AS amount,
    rs.contrat_id                                               AS contract_id
FROM datakf7_new.datakf7_new_remboursement_salaire AS rs FINAL
WHERE rs._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_financial_exchange
-- ============================================================
CREATE OR REPLACE VIEW fact_financial_exchange AS
SELECT
    fe.id                                               AS exchange_id,
    fe.date                                             AS exchange_date,
    toInt32(toYYYYMMDD(toDate(fe.date)))                AS exchange_date_key,
    fe.name                                             AS exchange_name,
    fe.description                                      AS description,
    fe.flow_in_out                                      AS is_inflow,
    fe.montant                                          AS amount,
    fe.devise_id                                        AS currency_id,
    fe.client_id                                        AS client_id,
    fe.provider_id                                      AS provider_id,
    fe.transporteur_id                                  AS transporter_id,
    fe.user_id                                          AS user_id
FROM datakf7_new.datakf7_new_financial_exchange AS fe FINAL
WHERE fe._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_payment_installment
-- ============================================================
CREATE OR REPLACE VIEW fact_payment_installment AS
SELECT
    tr.id                                               AS installment_id,
    tr.date_echeance                                    AS due_date,
    toInt32(toYYYYMMDD(toDate(tr.date_echeance)))       AS due_date_key,
    tr.description                                      AS description,
    tr.montant_tranche                                  AS amount,
    tr.statut_payement                                  AS is_paid,
    tr.created_at                                       AS created_at,
    toInt32(toYYYYMMDD(toDate(tr.created_at)))          AS created_date_key,
    tr.user_id                                          AS user_id,
    tr.facture_tranche                                  AS invoice_id,
    tr.bon_commande_tranche                             AS purchase_order_id,
    tr.demande_service_tranche                          AS service_request_id,
    tr.devise_id                                        AS currency_id
FROM datakf7_new.datakf7_new_tranche AS tr FINAL
WHERE tr._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_price_history
-- ============================================================
CREATE OR REPLACE VIEW fact_price_history AS
SELECT
    h.id                                                AS history_id,
    h.date_mis_ajoure                                   AS update_date,
    toInt32(toYYYYMMDD(toDate(h.date_mis_ajoure)))      AS update_date_key,
    h.produit_id                                        AS product_id,
    h.id_fact_ref_to_hist                               AS invoice_reference_id,
    h.ref_facture_achat                                 AS is_purchase_invoice_ref,
    h.type_cal                                          AS calculation_type,
    h.previous_price                                    AS previous_price,
    h.previous_quantity                                 AS previous_quantity,
    h.prix_historique_achat                             AS historical_purchase_price,
    h.prix_unitaire_applique                            AS applied_unit_price,
    h.quantite_historique_achat                         AS historical_purchase_quantity,
    h.ecart_valeur                                      AS value_gap
FROM datakf7_new.datakf7_new_historique AS h FINAL
WHERE h._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_consumption
-- ============================================================
CREATE OR REPLACE VIEW fact_consumption AS
SELECT
    lc.id                                               AS consumption_id,
    lc.date                                             AS consumption_date,
    toInt32(toYYYYMMDD(toDate(lc.date)))                AS consumption_date_key,
    lc.type                                             AS consumption_type,
    lc.type_vente                                       AS sale_type,
    lc.quantite                                         AS quantity,
    lc.cout_unitaire                                    AS unit_cost,
    lc.observation                                      AS observation,
    lc.depot_id                                         AS depot_id,
    lc.employe_id                                       AS employee_id,
    lc.produit_id                                       AS product_id
FROM datakf7_new.datakf7_new_ligne_consommation AS lc FINAL
WHERE lc._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_sale_tracking
-- ============================================================
CREATE OR REPLACE VIEW fact_sale_tracking AS
SELECT
    vt.id                                               AS tracking_id,
    vt.date_vente                                       AS sale_date,
    toInt32(toYYYYMMDD(toDate(vt.date_vente)))          AS sale_date_key,
    vt.id_vente                                         AS sale_id,
    vt.reglement                                        AS amount_settled,
    vt.total_vente                                      AS total_sale,
    vt.merged                                           AS is_merged,
    vt.user_id                                          AS user_id
FROM datakf7_new.datakf7_new_vente_tracking AS vt FINAL
WHERE vt._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_delivery_tracking
-- ============================================================
CREATE OR REPLACE VIEW fact_delivery_tracking AS
SELECT
    blt.id                                              AS tracking_id,
    blt.date_bl                                         AS delivery_date,
    toInt32(toYYYYMMDD(toDate(blt.date_bl)))            AS delivery_date_key,
    blt.id_bl                                           AS delivery_id,
    blt.provider_id                                     AS provider_id,
    blt.transporter_id                                  AS transporter_id,
    blt.ligne_facture_id                                AS invoice_line_id,
    blt.qty_achat                                       AS quantity_purchased,
    blt.qty_recu                                        AS quantity_received,
    blt.total_bl                                        AS delivery_total,
    blt.prix_transport                                  AS transport_price,
    blt.reglement                                       AS amount_settled,
    blt.paye                                            AS is_paid
FROM datakf7_new.datakf7_new_bon_livraison_tracking AS blt FINAL
WHERE blt._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_cashier_session
-- ============================================================
CREATE OR REPLACE VIEW fact_cashier_session AS
SELECT
    cl.id                                                       AS session_id,
    cl.date_debut_cloture                                       AS session_start,
    toInt32(toYYYYMMDD(toDate(cl.date_debut_cloture)))          AS session_start_date_key,
    cl.date_cloture                                             AS session_end,
    toInt32(toYYYYMMDD(toDate(cl.date_cloture)))                AS session_end_date_key,
    cl.etat_cloture                                             AS is_closed,
    cl.montant_cloture_espece                                   AS cash_amount,
    cl.montant_cloture_valide                                   AS validated_amount,
    cl.employer_id                                              AS employee_id,
    cl.id_tranche                                               AS installment_id
FROM datakf7_new.datakf7_new_cloture AS cl FINAL
WHERE cl._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_stock_by_depot
-- ============================================================
CREATE OR REPLACE VIEW fact_stock_by_depot AS
SELECT
    sd.id                       AS stock_depot_id,
    psd.produit_id              AS product_id,
    sd.depot_id_stock           AS depot_id,
    sd.quantite_stock           AS stock_quantity
FROM datakf7_new.datakf7_new_produit_stock_depots AS psd FINAL
JOIN datakf7_new.datakf7_new_stock_depot AS sd FINAL
    ON sd.id = psd.stock_depots_id AND sd._peerdb_is_deleted = 0
WHERE psd._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_employee_shift
-- ============================================================
CREATE OR REPLACE VIEW fact_employee_shift AS
SELECT
    us.id                                               AS assignment_id,
    us.employee_id                                      AS employee_id,
    us.shift_id                                         AS shift_id,
    us.active                                           AS is_active,
    us.valid_from                                       AS valid_from,
    toInt32(toYYYYMMDD(toDate(us.valid_from)))          AS valid_from_date_key,
    us.valid_to                                         AS valid_to,
    toInt32(toYYYYMMDD(toDate(us.valid_to)))            AS valid_to_date_key
FROM datakf7_new.datakf7_new_user_shift AS us FINAL
WHERE us._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_payment_status_history
-- ============================================================
CREATE OR REPLACE VIEW fact_payment_status_history AS
SELECT
    hep.id                                              AS history_id,
    hep.date_paiement                                   AS payment_date,
    toInt32(toYYYYMMDD(toDate(hep.date_paiement)))      AS payment_date_key,
    hep.employer_id                                     AS employee_id,
    hep.vente_id                                        AS sale_id
FROM datakf7_new.datakf7_new_historique_etat_paiement AS hep FINAL
WHERE hep._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_quote_conversion
-- ============================================================
CREATE OR REPLACE VIEW fact_quote_conversion AS
SELECT
    dc.id                                               AS conversion_id,
    dc.conversion_date                                  AS conversion_date,
    toInt32(toYYYYMMDD(toDate(dc.conversion_date)))     AS conversion_date_key,
    dc.reference                                        AS reference,
    dc.devis_id                                         AS quote_invoice_id,
    dc.facture_vente_id                                 AS sale_invoice_id
FROM datakf7_new.datakf7_new_devis_conversion AS dc FINAL
WHERE dc._peerdb_is_deleted = 0;

-- ============================================================
-- FACT: fact_sale_order
-- ============================================================
CREATE OR REPLACE VIEW fact_sale_order AS
SELECT DISTINCT
    id_commande     AS order_id
FROM datakf7_new.datakf7_new_ligne_commande FINAL
WHERE _peerdb_is_deleted = 0;

-- ============================================================
-- FACT LINES: fact_sale_order_lines
-- ============================================================
CREATE OR REPLACE VIEW fact_sale_order_lines AS
SELECT
    lc.id                                               AS order_line_id,
    lc.id_commande                                      AS order_id,
    lc.id_produit                                       AS product_id,
    lc.quantite                                         AS quantity,
    lc.prix_unitaire                                    AS unit_price,
    lc.prix_vente                                       AS selling_price,
    lc.montant_total                                    AS line_total,
    lc.remise_ligne_commande                            AS line_discount,
    lc.taxe_ligne_demmande                              AS line_tax,
    lc.type_vente                                       AS sale_type,
    lc.created_at                                       AS created_at,
    toInt32(toYYYYMMDD(toDate(lc.created_at)))          AS created_date_key
FROM datakf7_new.datakf7_new_ligne_commande AS lc FINAL
WHERE lc._peerdb_is_deleted = 0;
