args <- commandArgs(trailingOnly = TRUE)
name <- args[1]
n <- as.integer(args[2])
m <- as.integer(args[3])
src <- file(args[5], "rb")
dst <- file(args[6], "wb")
grid <- readBin(src, "double", m)
x <- readBin(src, "double", n)
if (name != "standardize") y <- readBin(src, "double", n)
if (name == "logit") base <- readBin(src, "double", n)
close(src)

kernel <- switch(name,
    logit = function() {
        ll <- score <- numeric(m)
        for (i in seq_len(n)) {
            eta <- grid + base[i]
            ll <- ll + (x[i]*eta - y[i]*log1p(exp(eta)))
            score <- score + (x[i] - y[i]*plogis(eta))
        }
        rbind(ll, score)
    },
    sensitivity = function() {
        total <- s <- numeric(m)
        for (i in seq_len(n)) {
            w <- 1/(grid + y[i])
            total <- total + w
            s <- s + w*x[i]
        }
        rbind(s/total, 1/sqrt(total))
    },
    standardize = function() {
        vapply(grid, function(shift) {
            p <- plogis(x + shift)
            c(mean(p), mean(p*(1-p)))
        }, numeric(2))
    }
)
for (i in 1:12) {
    start <- proc.time()[["elapsed"]]
    result <- kernel()
    elapsed <- proc.time()[["elapsed"]] - start
    if (i > 3) writeBin(c(elapsed, result), dst)
}
close(dst)
