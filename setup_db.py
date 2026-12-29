import sqlite3

def create_database():
    conn = sqlite3.connect("company_sales.db")
    cursor = conn.cursor()

    # Reset tables if re-running
    cursor.executescript("""
    DROP TABLE IF EXISTS orders;
    DROP TABLE IF EXISTS products;
    DROP TABLE IF EXISTS customers;

    CREATE TABLE customers (
        customer_id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        city TEXT NOT NULL,
        tier TEXT NOT NULL
    );

    CREATE TABLE products (
        product_id INTEGER PRIMARY KEY,
        product_name TEXT NOT NULL,
        category TEXT NOT NULL,
        unit_price REAL NOT NULL
    );

    CREATE TABLE orders (
        order_id INTEGER PRIMARY KEY,
        customer_id INTEGER,
        product_id INTEGER,
        quarter TEXT NOT NULL,
        quantity INTEGER NOT NULL,
        total_amount REAL NOT NULL,
        status TEXT NOT NULL,
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
        FOREIGN KEY (product_id) REFERENCES products(product_id)
    );
    """)

    # Insert sample customers
    customers = [
        (1, "Aarav Tech Solutions", "Pune", "Enterprise"),
        (2, "Meera Retail Corp", "Mumbai", "SMB"),
        (3, "Sahyadri Logistics", "Pune", "Enterprise"),
        (4, "Deccan Electronics Hub", "Bengaluru", "Enterprise"),
        (5, "Kiran Traders", "Nagpur", "SMB"),
    ]
    cursor.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)

    # Insert sample products
    products = [
        (101, "ProBook Laptop X1", "Electronics", 75000),
        (102, "ErgoMesh Office Chair", "Furniture", 15000),
        (103, "UltraWide 34 Monitor", "Electronics", 42000),
        (104, "Standing Desk Pro", "Furniture", 28000),
        (105, "CloudRouter 5G", "Networking", 12000),
    ]
    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)

    # Insert sample orders (Notice Electronics drops in Q4 due to cancelled/lower orders)
    orders = [
        (1001, 1, 101, "Q3", 20, 1500000, "Completed"),
        (1002, 4, 103, "Q3", 30, 1260000, "Completed"),
        (1003, 2, 102, "Q3", 40, 600000, "Completed"),
        (1004, 1, 101, "Q4", 8, 600000, "Completed"),
        (1005, 4, 103, "Q4", 10, 420000, "Completed"),
        (1006, 3, 104, "Q4", 35, 980000, "Completed"),
        (1007, 5, 105, "Q4", 50, 600000, "Completed"),
        (1008, 3, 101, "Q4", 12, 900000, "Cancelled"),
    ]
    cursor.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", orders)

    conn.commit()
    conn.close()
    print("Successfully created 'company_sales.db' with customers, products, and orders tables!")

if __name__ == "__main__":
    create_database()
