PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS monthly_usage;
DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS agents;
DROP TABLE IF EXISTS plans;

CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY NOT NULL,
    plan_name TEXT NOT NULL UNIQUE,
    line TEXT NOT NULL,
    monthly_price_inr REAL NOT NULL,
    data_cap_gb REAL NOT NULL
);

CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    phone TEXT NOT NULL UNIQUE,
    city TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    contract TEXT NOT NULL,
    tenure_months INTEGER NOT NULL,
    monthly_charges_inr REAL NOT NULL,
    support_calls_30d INTEGER NOT NULL DEFAULT 0,
    autopay INTEGER NOT NULL,
    signup_date TEXT,
    cancellation_reason TEXT,
    retention_offer_declined INTEGER NOT NULL,
    churned INTEGER NOT NULL,
    country TEXT NOT NULL DEFAULT 'India',
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id)
);

CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY NOT NULL,
    agent_name TEXT NOT NULL,
    city TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after REAL NOT NULL
);

CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY NOT NULL,
    subscriber_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    category TEXT NOT NULL,
    channel TEXT NOT NULL,
    priority TEXT NOT NULL,
    city TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    resolution_hours REAL,
    text TEXT NOT NULL,
    FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id),
    FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
);

CREATE TABLE monthly_usage (
    subscriber_id TEXT NOT NULL,
    month TEXT NOT NULL,
    data_gb REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month),
    FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id)
);