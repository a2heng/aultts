//! Backend runtime CLI (M2 frontend + V6 backend).

use std::time::Instant;
use backend::v6::{bench_conv_pair, write_wav, V6Model};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--bench-conv") => {
            let cin: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(256);
            let cout: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(512);
            let t: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(242);
            let iters: usize = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(20);
            let group: usize = args.get(6).and_then(|v| v.parse().ok()).unwrap_or(0);
            let threads: usize = std::env::var("TTS_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4);
            backend::threads::set_threads(threads);
            let (fp, q8, prep) = backend::threads::with_threads(|| {
                bench_conv_pair(cin, cout, t, iters, group)
            });
            println!(
                "bench-conv cin={cin} cout={cout} t={t} iters={iters} threads={threads} group={group} fp32={fp:.3}ms q8={q8:.3}ms prep={prep:.3}ms speedup={:.2}x",
                fp / q8
            );
        }
        Some("--tokens") => {
            let dir = args.get(2).cloned().unwrap_or_else(|| "weights".into());
            let text = args.get(3).cloned().unwrap_or_default();
            let eng = backend::v6_engine::EngineV6::new(&dir).expect("V6 engine load");
            let ts = eng.tokens(&text);
            println!("{}", ts.tokens.len());
            for i in 0..ts.tokens.len() {
                println!(
                    "{} {} {} {}",
                    ts.tokens[i], ts.word_start[i] as u8, ts.syl_start[i] as u8, ts.tail_punct[i]
                );
            }
        }
        Some("--run-tokens") => {
            let dir = args.get(2).cloned().unwrap_or_else(|| "weights".into());
            let tok_file = args.get(3).expect("tokens file");
            let out_wav = args.get(4).expect("out wav");
            let raw = std::fs::read_to_string(tok_file).unwrap();
            let mut lines = raw.lines();
            let n: usize = lines.next().unwrap().trim().parse().unwrap();
            let (mut tokens, mut ws, mut ss, mut tp) = (
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            );
            for _ in 0..n {
                let p: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
                tokens.push(p[0].parse::<u16>().unwrap());
                ws.push(p[1] != "0");
                ss.push(p[2] != "0");
                tp.push(p[3].parse::<u8>().unwrap());
            }
            let threads: usize = std::env::var("TTS_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4);
            backend::threads::set_threads(threads);
            let model = V6Model::load(
                &std::path::Path::new(&dir).join("backend_NV1.bin"),
                &std::path::Path::new(&dir).join("ids_v3.tsv"),
            );
            let loops: usize = std::env::var("TTS_LOOPS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
                .max(1);
            let voice = std::env::var("TTS_VOICE").unwrap_or_else(|_| "NV1".into());
            let speaker_id: usize = std::env::var("TTS_SPEAKER_ID")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let mut times = Vec::with_capacity(loops);
            let mut wav = Vec::new();
            for _ in 0..loops {
                let t0 = Instant::now();
                wav = backend::threads::with_threads(|| {
                    model.synth_from_tokens_spk(&tokens, &ws, &ss, &tp, &voice, speaker_id)
                });
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            write_wav(std::path::Path::new(out_wav), &wav);
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "V6 tokens={} wav={} samples ({:.2}s) min={:.1} med={:.1} ms RTF={:.3} threads={}",
                n,
                wav.len(),
                wav.len() as f32 / 24000.0,
                times[0],
                times[times.len() / 2],
                times[0] / (wav.len() as f64 / 24.0).max(1e-6),
                threads
            );
        }
        Some("--help") | Some("-h") | None => {
            eprintln!(
                "usage: aultts-backend <text> [--weights DIR] [--out WAV] [--light] [--threads N]\n\
                 \x20      aultts-backend --tokens [DIR] <text>\n\
                 \x20      aultts-backend --run-tokens [DIR] tokens.txt out.wav\n\
                 \x20      aultts-backend --bench-conv [CIN COUT T ITERS GROUP]"
            );
            if args.get(1).is_none() { std::process::exit(2); }
        }
        Some(first) => {
            let text = first.to_string();
            let mut dir = "weights".to_string();
            let mut out = "v6.wav".to_string();
            let mut light = false;
            let mut i = 2usize;
            while i < args.len() {
                if args[i] == "--weights" && i + 1 < args.len() {
                    dir = args[i + 1].clone();
                    i += 2;
                    continue;
                }
                if args[i] == "--out" && i + 1 < args.len() {
                    out = args[i + 1].clone();
                    i += 2;
                    continue;
                }
                if args[i] == "--light" {
                    light = true;
                    i += 1;
                    continue;
                }
                if args[i] == "--threads" && i + 1 < args.len() {
                    backend::threads::set_threads(args[i + 1].parse().unwrap_or(0));
                    i += 2;
                    continue;
                }
                i += 1;
            }
            let mut eng = backend::v6_engine::EngineV6::new(&dir).expect("V6 engine load");
            if let Ok(sid) = std::env::var("TTS_SPEAKER_ID") {
                if let Ok(v) = sid.parse::<usize>() {
                    eng.set_speaker_id(v);
                }
            }
            if light {
                eng.set_light(true);
            }
            let t0 = Instant::now();
            let wav = eng.render(&text);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            write_wav(std::path::Path::new(&out), &wav);
            println!(
                "V6 text -> {} samples ({:.2}s) in {:.1} ms RTF={:.3}",
                wav.len(),
                wav.len() as f32 / 24000.0,
                ms,
                ms / (wav.len() as f64 / 24.0).max(1e-6)
            );
        }
    }
}
