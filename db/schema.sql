-- Схема бази PostGIS для даних про громадський транспорт Львова.
-- Координати зберігаються в WGS84 (SRID 4326). Відстані рахуються через geography, тобто в метрах.
-- Скрипт повторювано безпечний: наявні таблиці не змінюються.

CREATE EXTENSION IF NOT EXISTS postgis;

-- Маршрути з розкладу (GTFS routes).
CREATE TABLE IF NOT EXISTS routes (
    route_id    text PRIMARY KEY,
    short_name  text,
    long_name   text,
    route_type  integer
);

-- Зупинки; точка геометрії обчислюється з координат автоматично.
CREATE TABLE IF NOT EXISTS stops (
    stop_id  text PRIMARY KEY,
    name     text,
    lon      double precision NOT NULL,
    lat      double precision NOT NULL,
    geom     geometry(Point, 4326)
             GENERATED ALWAYS AS (ST_SetSRID(ST_MakePoint(lon, lat), 4326)) STORED
);
CREATE INDEX IF NOT EXISTS stops_geog_idx ON stops USING gist ((geom::geography));

-- Лінії маршрутів (GTFS shapes).
CREATE TABLE IF NOT EXISTS shapes (
    shape_id  text PRIMARY KEY,
    route_id  text,
    geom      geometry(LineString, 4326) NOT NULL
);
CREATE INDEX IF NOT EXISTS shapes_geog_idx ON shapes USING gist ((geom::geography));
CREATE INDEX IF NOT EXISTS shapes_route_idx ON shapes (route_id);

-- Позиції машин, зіставлені з лініями маршрутів.
CREATE TABLE IF NOT EXISTS vehicle_positions (
    vehicle_id  text NOT NULL,
    ts          timestamptz NOT NULL,
    route_id    text,
    trip_id     text,
    shape_id    text,
    state       text,
    lon         double precision NOT NULL,
    lat         double precision NOT NULL,
    speed_mps   real,
    bearing     real,
    geom        geometry(Point, 4326)
                GENERATED ALWAYS AS (ST_SetSRID(ST_MakePoint(lon, lat), 4326)) STORED,
    PRIMARY KEY (vehicle_id, ts)
);
CREATE INDEX IF NOT EXISTS positions_geog_idx ON vehicle_positions USING gist ((geom::geography));
CREATE INDEX IF NOT EXISTS positions_ts_idx ON vehicle_positions (ts);

-- Аномалії часу проїзду між зупинками (відрізок лінії як геометрія).
CREATE TABLE IF NOT EXISTS anomalies (
    id            bigserial PRIMARY KEY,
    vehicle_id    text,
    route_id      text,
    route_name    text,
    shape_id      text,
    stop_idx      integer,
    t_from        timestamptz,
    t_to          timestamptz,
    travel_s      double precision,
    expected_s    double precision,
    z1            double precision,
    z3            double precision,
    level         text,
    is_synthetic  boolean NOT NULL DEFAULT false,
    geom          geometry(LineString, 4326)
);
CREATE INDEX IF NOT EXISTS anomalies_geog_idx ON anomalies USING gist ((geom::geography));
CREATE INDEX IF NOT EXISTS anomalies_t_idx ON anomalies (t_from);

-- Кластери відрізків за добовим профілем швидкості.
CREATE TABLE IF NOT EXISTS segment_clusters (
    seg_key       text PRIMARY KEY,
    route_id      text,
    route_name    text,
    cluster       integer,
    label         text,
    severity      integer,
    peak_ratio    double precision,
    speed_kmh     double precision,
    is_synthetic  boolean NOT NULL DEFAULT false,
    geom          geometry(LineString, 4326)
);
CREATE INDEX IF NOT EXISTS clusters_geog_idx ON segment_clusters USING gist ((geom::geography));

-- Зв'язок маршрутів і зупинок: упорядкований перелік зупинок кожної лінії (shape) маршруту.
CREATE TABLE IF NOT EXISTS route_stops (
    route_id   text NOT NULL,
    shape_id   text NOT NULL,
    stop_seq   integer NOT NULL,          -- порядковий номер зупинки на лінії, з нуля
    stop_id    text NOT NULL,
    along_m    double precision,          -- відстань від початку лінії, м
    seg_len_m  double precision,          -- довжина відрізка до наступної зупинки, м
    n_trips    integer,                   -- рейсів розкладу, що йдуть цією лінією
    PRIMARY KEY (shape_id, stop_seq)
);
CREATE INDEX IF NOT EXISTS route_stops_route_idx ON route_stops (route_id);
CREATE INDEX IF NOT EXISTS route_stops_stop_idx ON route_stops (stop_id);
COMMENT ON TABLE route_stops IS 'Зупинки маршрутів у порядку проїзду (за лінією, shape)';

-- Довідник машин, зібраний із позицій: коли вперше й востаннє бачили, скільки позицій, на яких маршрутах.
CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id    text PRIMARY KEY,
    first_seen    timestamptz,
    last_seen     timestamptz,
    n_positions   bigint,
    n_days        integer,
    n_routes      integer,
    main_route_id text                    -- маршрут із найбільшою кількістю позицій
);
COMMENT ON TABLE vehicles IS 'Машини, що траплялись у потоці позицій (обчислюється з vehicle_positions)';

-- Результати аналітики мережі й швидкостей у «вузькому» вигляді: один рядок на одне значення показника.
CREATE TABLE IF NOT EXISTS analytical_results (
    id            bigserial PRIMARY KEY,
    source        text NOT NULL,          -- файл-джерело, наприклад route_stats
    entity_type   text NOT NULL,          -- network, route, stop, node
    entity_id     text NOT NULL,          -- ідентифікатор об'єкта ('all' для мережі)
    metric        text NOT NULL,
    period        text,                   -- година, день тижня тощо, якщо показник залежить від періоду
    value         double precision,
    is_synthetic  boolean NOT NULL DEFAULT false,
    computed_at   timestamptz
);
CREATE INDEX IF NOT EXISTS analytical_entity_idx ON analytical_results (entity_type, entity_id);
CREATE INDEX IF NOT EXISTS analytical_metric_idx ON analytical_results (metric);
COMMENT ON TABLE analytical_results IS 'Показники аналітики: маршрути, вузли, зупинки, мережа (швидкості, скупчення, покриття)';

-- Результати моделей машинного навчання: порівняння методів і метрики якості.
CREATE TABLE IF NOT EXISTS ml_results (
    id            bigserial PRIMARY KEY,
    task          text NOT NULL,          -- clustering, anomalies, anomaly_benchmark, eta
    method        text NOT NULL,
    scope         text NOT NULL,          -- рівень або горизонт, до якого належить метрика
    metric        text NOT NULL,
    value         double precision,
    params        jsonb,                  -- параметри запуску й розмір вибірки
    is_synthetic  boolean NOT NULL DEFAULT false,
    computed_at   timestamptz
);
CREATE INDEX IF NOT EXISTS ml_task_idx ON ml_results (task, method);
COMMENT ON TABLE ml_results IS 'Метрики методів ML: кластеризація, аномалії, прогноз прибуття';