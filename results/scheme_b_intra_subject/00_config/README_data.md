# Data run main_v5b_sd

Skema `question`, hash konfigurasi `393618b71e5a`, dibuat 2026-10-30T09:58:40.

## Berkas

| Berkas | Isi |
| --- | --- |
| `00_config/config.json` | seluruh pengaturan notebook, nama run, skema, waktu dibuat, hash |
| `00_config/environment.json` | versi Python, torch, torch_geometric, numpy, scipy, sklearn, pandas, device |
| `00_config/run_manifest.json, status.json, progress.jsonl` | manifest run, status tahap, log kemajuan |
| `01_data_eda/participants.csv` | partisipan yang dipakai |
| `01_data_eda/recording_summary.csv` | ringkasan rekaman mentah per partisipan (Gambar 4.1) |
| `01_data_eda/preprocess_summary.csv` | jumlah window terinterpolasi per partisipan (Gambar 4.1) |
| `02_preprocessing_and_graphs/window_metadata/{participant}.csv` | 180 baris per partisipan, satu per window 1 detik |
| `02_preprocessing_and_graphs/graphs/{participant}.npz` | plv (36 x 8 x 8, tanpa satuan, 0-1), log_alpha, log_beta (36 x 8, log10 µV²/Hz), strength (36 x 8, jumlah PLV), x_norm (36 x 8 x 3, z-score urutan log_alpha, log_beta, strength), edge_weight (36 x 56, PLV mentah sesuai urutan EDGE_INDEX: 28 pasangan i<j lalu 28 arah balik), trial, stimulant, session (36) |
| `02_preprocessing_and_graphs/example_segment.npz` | participant, channel_names, fs (Hz), raw dan filtered (8 x 1250, µV), segmen trial 1 segmen 1 untuk Gambar 4.2 |
| `03_folds/folds_{task}.csv` | skema A: participant, class, fold_id. Skema B: fold, test_block, val_block, train_blocks |
| `04_training/{task}/fold_k/history.csv` | per epoch |
| `04_training/{task}/fold_k/selected_epoch.json` | epoch terpilih, val_acc, val_loss, stop_reason (early_stop atau max_epochs), epochs_run |
| `04_training/{task}/fold_k/best.pt` | bobot model terpilih (torch state_dict) beserta epoch |
| `04_training/{task}/fold_k/DONE.json` | ringkasan fold: partisipan dan blok, jumlah graf, epoch terpilih |
| `04_training/{task}/fold_k/val_probs.csv, test_probs.csv` | per graf validasi dan test |
| `04_training/{task}/fold_k/test_embeddings.npz` | emb (graf test x 32, hasil global_mean_pool), participant, gidx, label (0 atau 1) |
| `05_evaluation/metrics.csv` | satu baris per tugas |
| `05_evaluation/participant_predictions_{task}.csv` | satu baris per partisipan |
| `05_evaluation/confusion_{task}.csv` | TP, FP, FN, TN per kelas |
| `06_xai/{task}/fold_k/{participant}.npz` | edge_mask_raw (graf x 5 x 56, 0-1), pair_scores (graf x 5 x 28, jumlah dua arah), top7 (graf x 5 x 7, indeks pasangan), random_scores (graf x 5 x 28, seragam [0,1)), random_top7 (graf x 5 x 7), graph_index (graf) |
| `06_xai/{task}/fold_k/{participant}.csv` | per graf per pengulangan |
| `06_xai/{task}/fold_k/DONE.json` | penanda fold selesai, implementasi (batched atau pyg), lama proses (detik) |
| `06_xai/batched_verification.json` | perbandingan versi batch dengan GNNExplainer() PyG: selisih mask, 7 teratas sama, selisih fidelity, waktu |
| `06_xai/stability_{task}.csv` | per graf: SHD tiap pasang pengulangan dan rata-ratanya, untuk penjelasan dan acak |
| `06_xai/summary_quality.csv` | satu baris per tugas |
| `06_xai/class_pair_frequency.csv` | 28 baris per tugas dan kelas |
| `07_visualization/*.png` | Gambar 4.1 (eda_recordings, eda_interpolated_windows), Gambar 4.2 (prep_signal_to_graph_*), Gambar 4.3 (eval_learning_curves_*), Gambar 4.4 (eval_participant_probs), eval_confusion |
| `08_notebook_full_run/` | notebook yang sudah dijalankan |
| `02_preprocessing_and_graphs/plv_participant_mean.csv` | rata-rata PLV per partisipan per pasangan |
| `02_preprocessing_and_graphs/plv_class_mean.csv` | rata-rata PLV per kelas per pasangan, deskriptif |
| `06_xai/quality_per_participant.csv` | fidelity dan SHD per partisipan |
| `06_xai/class_pair_score_mean.csv` | rata-rata skor pasangan GNNExplainer per kelas |

## Kolom CSV

| Kolom | Arti |
| --- | --- |
| `FN` | false negative |
| `FP` | false positive |
| `TN` | true negative |
| `TP` | true positive untuk kelas di kolom class |
| `accuracy` | jumlah benar / n |
| `binomial_p` | P(X >= correct), n, peluang 0,5, satu sisi |
| `class` | kelas ILS dari nama folder |
| `class_0` | nama kelas 0 |
| `class_1` | nama kelas 1 |
| `correct` | True bila pred = y_true |
| `count` | jumlah kemunculan pasangan di 7 teratas |
| `duration_s` | durasi rekaman (detik) |
| `effective_hz` | jumlah sampel dibagi durasi (Hz) |
| `epoch` | nomor epoch |
| `f1_0` | F1 kelas 0 |
| `f1_1` | F1 kelas 1 |
| `f1_macro` | rata-rata F1 dua kelas |
| `fidelity_minus` | p_full - p_keep, bertanda |
| `fidelity_plus` | p_full - p_delete |
| `fold` | nomor fold |
| `frequency` | count / n_explanations |
| `graph_index` | indeks graf 0-35 dalam partisipan (gidx) |
| `interpolated` | True bila window diinterpolasi ke 250 sampel |
| `k` | ukuran penjelasan (pasangan) |
| `logit` | keluaran model sebelum sigmoid |
| `min_original_samples` | jumlah sampel asli terkecil dalam satu window |
| `n` | jumlah partisipan |
| `n_explanations` | jumlah graf x 5 pengulangan |
| `n_graphs` | jumlah graf |
| `n_minus_better` | jumlah partisipan dengan fidelity_minus < random_fidelity_minus |
| `n_participants` | jumlah partisipan |
| `n_plus_better` | jumlah partisipan dengan fidelity_plus > random_fidelity_plus |
| `original_samples` | jumlah sampel asli sebelum interpolasi |
| `p_delete` | p(yhat | graf tanpa 7 pasangan penjelasan) |
| `p_delete_random` | p(yhat | graf tanpa 7 pasangan acak) |
| `p_full` | p(yhat | graf penuh) |
| `p_keep` | p(yhat | graf hanya 7 pasangan penjelasan) |
| `p_keep_random` | p(yhat | graf hanya 7 pasangan acak) |
| `pair` | nama pasangan channel |
| `pair_index` | indeks pasangan 0-27 |
| `participant` | kode partisipan, misalnya ACT01 |
| `plv_mean` | rata-rata PLV mentah (per partisipan: 36 graf, per kelas: antarpartisipan) |
| `plv_sd` | simpangan baku PLV antarpartisipan dalam kelas |
| `precision_0` | presisi kelas 0 |
| `precision_1` | presisi kelas 1 |
| `pred` | kelas prediksi partisipan (1 bila prob_1 >= 0,5) |
| `prob_1` | probabilitas kelas 1 = sigmoid(logit). Di prediksi partisipan, rata-rata probabilitas graf test |
| `r` | nomor pengulangan GNNExplainer 0-4 |
| `random_fidelity_minus` | p_full - p_keep_random, bertanda |
| `random_fidelity_plus` | p_full - p_delete_random |
| `random_shd` | stability penjelasan acak |
| `random_shd_mean` | rata-rata SHD 10 pasang penjelasan acak |
| `random_shd_r0_r1` | SHD penjelasan acak pengulangan 0 dan 1 |
| `random_shd_r0_r2` | SHD penjelasan acak pengulangan 0 dan 2 |
| `random_shd_r0_r3` | SHD penjelasan acak pengulangan 0 dan 3 |
| `random_shd_r0_r4` | SHD penjelasan acak pengulangan 0 dan 4 |
| `random_shd_r1_r2` | SHD penjelasan acak pengulangan 1 dan 2 |
| `random_shd_r1_r3` | SHD penjelasan acak pengulangan 1 dan 3 |
| `random_shd_r1_r4` | SHD penjelasan acak pengulangan 1 dan 4 |
| `random_shd_r2_r3` | SHD penjelasan acak pengulangan 2 dan 3 |
| `random_shd_r2_r4` | SHD penjelasan acak pengulangan 2 dan 4 |
| `random_shd_r3_r4` | SHD penjelasan acak pengulangan 3 dan 4 |
| `random_top7` | 7 pasangan acak, dipisah titik koma |
| `rank` | peringkat frekuensi dalam kelas |
| `raw_rows` | jumlah baris CSV EEG |
| `recall_0` | recall kelas 0 |
| `recall_1` | recall kelas 1 |
| `recording_date` | tanggal rekaman |
| `run` | nama run |
| `scheme` | participant (skema A) atau question (skema B) |
| `score_mean` | rata-rata skor pasangan GNNExplainer (dua arah dijumlahkan), per partisipan dulu lalu antarpartisipan |
| `score_sd` | simpangan baku skor pasangan antarpartisipan dalam kelas |
| `session` | sesi 1-2 dalam satu soal |
| `session_start` | waktu Session Started dari log |
| `shd` | stability, rata-rata SHD per partisipan lalu antarpartisipan |
| `shd_mean` | rata-rata SHD 10 pasang pengulangan |
| `shd_r0_r1` | SHD penjelasan pengulangan 0 dan 1 |
| `shd_r0_r2` | SHD penjelasan pengulangan 0 dan 2 |
| `shd_r0_r3` | SHD penjelasan pengulangan 0 dan 3 |
| `shd_r0_r4` | SHD penjelasan pengulangan 0 dan 4 |
| `shd_r1_r2` | SHD penjelasan pengulangan 1 dan 2 |
| `shd_r1_r3` | SHD penjelasan pengulangan 1 dan 3 |
| `shd_r1_r4` | SHD penjelasan pengulangan 1 dan 4 |
| `shd_r2_r3` | SHD penjelasan pengulangan 2 dan 3 |
| `shd_r2_r4` | SHD penjelasan pengulangan 2 dan 4 |
| `shd_r3_r4` | SHD penjelasan pengulangan 3 dan 4 |
| `sparsity` | 1 - k/28 |
| `stimulant` | nomor blok soal 1-6 (2 trial) |
| `subject_id` | nomor subjek di folder dataset |
| `task` | tugas AR atau VV |
| `test_block` | skema B: blok soal test |
| `timestamp_dup_fraction` | proporsi timestamp ganda |
| `timestamp_start` | waktu mulai window |
| `top7` | 7 pasangan penjelasan, dipisah titik koma |
| `train_acc` | akurasi graf training (ambang 0,5) |
| `train_blocks` | skema B: blok soal training, dipisah titik koma |
| `train_loss` | BCE rata-rata data training |
| `trial` | nomor trial 1-12 (15 window) |
| `val_acc` | akurasi graf validasi (ambang 0,5) |
| `val_block` | skema B: blok soal validasi |
| `val_loss` | BCE rata-rata data validasi |
| `window` | nomor window 1-15 dalam trial |
| `windows_interpolated` | jumlah window dengan kurang dari 250 sampel yang diinterpolasi |
| `y_true` | label 0 = kelas pertama, 1 = kelas kedua di TASKS |
| `yhat` | kelas prediksi model pada graf penuh |
| `zero_rows` | baris dengan delapan channel bernilai nol |

## Pasangan channel

Indeks pasangan 0-27: 0 = Fp1-Fp2, 1 = Fp1-F3, 2 = Fp1-F4, 3 = Fp1-C3, 4 = Fp1-C4, 5 = Fp1-O1, 6 = Fp1-O2, 7 = Fp2-F3, 8 = Fp2-F4, 9 = Fp2-C3, 10 = Fp2-C4, 11 = Fp2-O1, 12 = Fp2-O2, 13 = F3-F4, 14 = F3-C3, 15 = F3-C4, 16 = F3-O1, 17 = F3-O2, 18 = F4-C3, 19 = F4-C4, 20 = F4-O1, 21 = F4-O2, 22 = C3-C4, 23 = C3-O1, 24 = C3-O2, 25 = C4-O1, 26 = C4-O2, 27 = O1-O2
