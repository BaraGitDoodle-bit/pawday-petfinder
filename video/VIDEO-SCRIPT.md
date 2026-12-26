# PawDay walkthrough — script (2:36, ≤3:00)

Slideshow render `pawday-walkthrough.mp4` (1920×1080). No voice narration —
bilingual subtitles burned in (EN main, ID below), embedded as subtitle tracks,
and exported as `pawday.en.srt` / `pawday.id.srt`. Re-render after real-data
retrain + live deploy. Rebuild: `python3 video/build_video.py`, then ffmpeg
concat (see `video/concat.txt` timings).

| Time | Slide | EN subtitle | ID subtitle |
|---|---|---|---|
| 0:00–0:12 | 01-title | PawDay: a daily pet moment that funds a day of care. | PawDay: momen hewan harian yang mendanai satu hari perawatan. |
| 0:12–0:30 | 02-problem | A flat Donate button ignores what makes each pet story convert. | Tombol Donasi yang datar mengabaikan hal yang membuat tiap cerita hewan berhasil. |
| 0:30–0:48 | 03-daily | One pet a day. A streak keeps donors coming back. | Satu hewan per hari. Streak membuat donatur kembali lagi. |
| 0:48–1:06 | 04-model | Eight features, logistic regression, entirely on-device. | Delapan fitur, regresi logistik, sepenuhnya di perangkat pengguna. |
| 1:06–1:26 | 05-demo | The demo shows the propensity, the ask, and why — instantly. | Demo menampilkan probabilitas, nominal saran, dan alasannya — seketika. |
| 1:26–1:46 | 06-validation | Test AUC 0.678 on synthetic data — labelled as such, not oversold. | AUC uji 0,678 pada data sintetis — dilabeli apa adanya, tidak dilebihkan. |
| 1:46–2:02 | 07-policy | Tiered asks simulate $1.82 versus $1.31 per visitor. | Nominal bertingkat mensimulasikan $1,82 berbanding $1,31 per pengunjung. |
| 2:02–2:20 | 08-cost | About zero dollars per thousand users, versus $160 raised conservatively. | Sekitar nol dolar per seribu pengguna, berbanding $160 terkumpul secara konservatif. |
| 2:20–2:36 | 09-close | Small model, daily habit, funded days of care. Thank you. | Model kecil, kebiasaan harian, hari-hari perawatan yang terdanai. Terima kasih. |

Honesty note: model is the labelled synthetic demo (AUC 0.678); all revenue
figures are simulation. Do not upload until numbers are refreshed post-retrain
and Bara approves.
