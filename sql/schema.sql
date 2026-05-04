-- Extension cho vector similarity
CREATE EXTENSION IF NOT EXISTS vector;

-- Drop tables nếu tồn tại (cho phép re-init)
DROP TABLE IF EXISTS features CASCADE;
DROP TABLE IF EXISTS audio_files CASCADE;
DROP TABLE IF EXISTS instruments CASCADE;
DROP TABLE IF EXISTS feature_stats CASCADE;

-- Bảng nhạc cụ
CREATE TABLE instruments (
    id SERIAL PRIMARY KEY,
    name VARCHAR(50) UNIQUE NOT NULL,
    family VARCHAR(20) NOT NULL,
    description TEXT
);

-- Seed 7 nhạc cụ
INSERT INTO instruments (name, family, description) VALUES
    ('violin',      'bowed',   'Đàn violin (vĩ cầm)'),
    ('viola',       'bowed',   'Đàn viola (vĩ cầm trung)'),
    ('cello',       'bowed',   'Đàn cello (vĩ cầm trầm)'),
    ('Double Bass', 'bowed',   'Đàn contrabass'),
    ('Guitar',      'plucked', 'Đàn guitar cổ điển'),
    ('mandolin',    'plucked', 'Đàn mandolin'),
    ('banjo',       'plucked', 'Đàn banjo');

-- Bảng metadata file
CREATE TABLE audio_files (
    id SERIAL PRIMARY KEY,
    instrument_id INT REFERENCES instruments(id),
    filename VARCHAR(255) NOT NULL,
    filepath TEXT NOT NULL,
    pitch VARCHAR(20),
    duration_label VARCHAR(20),
    dynamics VARCHAR(30),
    technique VARCHAR(80),
    duration_sec FLOAT,
    sample_rate INT,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX audio_files_instrument_idx ON audio_files(instrument_id);

-- Bảng đặc trưng
CREATE TABLE features (
    audio_file_id INT PRIMARY KEY REFERENCES audio_files(id) ON DELETE CASCADE,

    -- Timbre group (36 cols)
    mfcc_1_mean FLOAT, mfcc_2_mean FLOAT, mfcc_3_mean FLOAT, mfcc_4_mean FLOAT,
    mfcc_5_mean FLOAT, mfcc_6_mean FLOAT, mfcc_7_mean FLOAT, mfcc_8_mean FLOAT,
    mfcc_9_mean FLOAT, mfcc_10_mean FLOAT, mfcc_11_mean FLOAT, mfcc_12_mean FLOAT, mfcc_13_mean FLOAT,
    mfcc_1_std FLOAT, mfcc_2_std FLOAT, mfcc_3_std FLOAT, mfcc_4_std FLOAT,
    mfcc_5_std FLOAT, mfcc_6_std FLOAT, mfcc_7_std FLOAT, mfcc_8_std FLOAT,
    mfcc_9_std FLOAT, mfcc_10_std FLOAT, mfcc_11_std FLOAT, mfcc_12_std FLOAT, mfcc_13_std FLOAT,
    spectral_centroid_mean FLOAT, spectral_centroid_std FLOAT,
    spectral_bandwidth_mean FLOAT, spectral_bandwidth_std FLOAT,
    spectral_rolloff_mean FLOAT, spectral_rolloff_std FLOAT,
    spectral_contrast_mean FLOAT, spectral_contrast_std FLOAT,
    spectral_flatness_mean FLOAT, spectral_flatness_std FLOAT,

    -- Harmony group (16 cols)
    chroma_1_mean FLOAT, chroma_2_mean FLOAT, chroma_3_mean FLOAT, chroma_4_mean FLOAT,
    chroma_5_mean FLOAT, chroma_6_mean FLOAT, chroma_7_mean FLOAT, chroma_8_mean FLOAT,
    chroma_9_mean FLOAT, chroma_10_mean FLOAT, chroma_11_mean FLOAT, chroma_12_mean FLOAT,
    f0_mean FLOAT, f0_std FLOAT,
    hnr_mean FLOAT, hnr_std FLOAT,

    -- Dynamics group (8 cols)
    zcr_mean FLOAT, zcr_std FLOAT,
    rms_mean FLOAT, rms_std FLOAT,
    attack_time FLOAT, decay_time FLOAT,
    tempo FLOAT, onset_rate FLOAT,

    -- Vector embedding (z-score + weighted)
    embedding vector(60) NOT NULL
);

CREATE INDEX features_embedding_idx ON features
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 10);

-- Bảng thống kê đặc trưng (μ, σ, group, weight)
CREATE TABLE feature_stats (
    feature_name VARCHAR(50) PRIMARY KEY,
    feature_index INT NOT NULL,
    mean_value FLOAT NOT NULL,
    std_value FLOAT NOT NULL,
    group_name VARCHAR(20) NOT NULL,
    group_weight FLOAT NOT NULL
);

CREATE INDEX feature_stats_index_idx ON feature_stats(feature_index);
