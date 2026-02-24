use std::env;
use std::process;
use std::time::Instant;

fn compute_cost(x: &[f64], y: &[f64], w: f64, b: f64) -> f64 {
    let m = x.len() as f64;
    let mut cost = 0.0;

    for i in 0..x.len() {
        let f_wb = w * x[i] + b;
        let d = f_wb - y[i];
        cost += d * d;
    }

    (1.0 / (2.0 * m)) * cost
}

fn build_benchmark_dataset(size: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = Vec::with_capacity(size);
    let mut y = Vec::with_capacity(size);

    for i in 0..size {
        let xi = ((i % 1000) as f64) * 0.5;
        x.push(xi);
        y.push(2.5 * xi + 7.0);
    }

    (x, y)
}

fn parse_positive_usize(flag: &str, value: &str) -> usize {
    match value.parse::<usize>() {
        Ok(parsed) if parsed > 0 => parsed,
        _ => {
            eprintln!("{flag} must be a positive integer, got: {value}");
            process::exit(2);
        }
    }
}

fn parse_args() -> (usize, usize, usize) {
    let mut size = 10000usize;
    let mut iterations = 300usize;
    let mut repeats = 5usize;

    let args: Vec<String> = env::args().collect();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("Missing value for --size");
                    process::exit(2);
                }
                size = parse_positive_usize("--size", &args[i + 1]);
                i += 2;
            }
            "--iterations" => {
                if i + 1 >= args.len() {
                    eprintln!("Missing value for --iterations");
                    process::exit(2);
                }
                iterations = parse_positive_usize("--iterations", &args[i + 1]);
                i += 2;
            }
            "--repeats" => {
                if i + 1 >= args.len() {
                    eprintln!("Missing value for --repeats");
                    process::exit(2);
                }
                repeats = parse_positive_usize("--repeats", &args[i + 1]);
                i += 2;
            }
            "--help" | "-h" => {
                println!("Usage: benchmark_gradient_descent_rust [--size N] [--iterations N] [--repeats N]");
                process::exit(0);
            }
            unknown => {
                eprintln!("Unknown argument: {unknown}");
                process::exit(2);
            }
        }
    }

    (size, iterations, repeats)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let middle = sorted.len() / 2;

    if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

fn format_samples(values: &[f64]) -> String {
    let mut out = String::new();
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{value:.2}"));
    }
    out
}

fn main() {
    let (size, iterations, repeats) = parse_args();
    let (x, y) = build_benchmark_dataset(size);

    let w = 2.5f64;
    let b = 7.0f64;
    let mut checksum = 0.0f64;

    let _ = compute_cost(&x, &y, w, b);

    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        for _ in 0..iterations {
            checksum += compute_cost(&x, &y, w, b);
        }
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        samples.push(elapsed_ns / iterations as f64);
    }

    println!("Rust benchmark (compute_cost)");
    println!("dataset_size={size}");
    println!("iterations_per_repeat={iterations}");
    println!("repeats={repeats}");
    println!("ns_per_op_samples={}", format_samples(&samples));
    println!("mean_ns_per_op={:.2}", mean(&samples));
    println!("median_ns_per_op={:.2}", median(&samples));
    println!("checksum={checksum:.6}");
}
