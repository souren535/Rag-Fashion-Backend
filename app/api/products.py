from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import Connection, text

from app.core.database import get_db

router = APIRouter(prefix="/products", tags=["products"])

COLUMNS = "id, name, brand, gender, category, colour, price, description, image_url"


@router.get("")
def list_products(
    q: str | None = None,
    category: str | None = None,
    gender: str | None = None,
    max_price: float | None = None,
    size: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Connection = Depends(get_db),
):
    sql = text(f"""
        SELECT {COLUMNS} FROM products p
        WHERE (CAST(:q AS text) IS NULL OR name ILIKE '%' || :q || '%')
          AND (CAST(:category AS text) IS NULL OR category = :category)
          AND (CAST(:gender AS text) IS NULL OR gender IN (:gender, 'Unisex'))
          AND (CAST(:max_price AS numeric) IS NULL OR price <= :max_price)
          AND (CAST(:size AS text) IS NULL OR EXISTS (
                SELECT 1 FROM product_variants v
                WHERE v.product_id = p.id AND v.size = :size AND v.stock > 0))
        ORDER BY id LIMIT :limit OFFSET :offset
    """)
    params = dict(q=q, category=category, gender=gender, max_price=max_price,
                  size=size, limit=limit, offset=offset)
    return db.execute(sql, params).mappings().all()


@router.get("/{product_id}")
def get_product(product_id: int, db: Connection = Depends(get_db)):
    product = db.execute(
        text(f"SELECT {COLUMNS} FROM products WHERE id = :id"), {"id": product_id}
    ).mappings().first()
    if not product:
        raise HTTPException(404, "Product not found")
    variants = db.execute(
        text("SELECT size, stock FROM product_variants WHERE product_id = :id"),
        {"id": product_id},
    ).mappings().all()
    return {**product, "variants": variants}
