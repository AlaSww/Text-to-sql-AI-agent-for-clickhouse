# Business metric mapping for consistent column usage
# Maps business terms to (column_name, table_name) pairs
# Customize this for your specific database schema

METRIC_MAP = {
    # Sales/Revenue metrics
    "sales": ("revenue", "fact_sales"),
    "total_sales": ("revenue", "fact_sales"),
    "revenue": ("revenue", "fact_sales"),
    "turnover": ("revenue", "fact_sales"),

    # Profit metrics
    "net_sales": ("revenue", "fact_sales"),
    "profit": ("profit_margin", "fact_sales"),
    "margin": ("profit_margin", "fact_sales"),

    # Quantity metrics
    "quantity": ("quantity", "fact_sales"),
    "units": ("quantity", "fact_sales"),

    # Invoice metrics
    "invoice_total": ("line_total", "fact_invoice"),
    "invoice_amount": ("line_total", "fact_invoice"),
    "selling_price": ("unit_price", "fact_invoice"),
    "purchase_price": ("purchase_price", "fact_invoice"),
}
