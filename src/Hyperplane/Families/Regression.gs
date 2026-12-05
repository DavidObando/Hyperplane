package Hyperplane

import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Security.Cryptography
import System.Text
import System.Text.Json.Nodes
import System.Threading

// The fitted predictor of a regression family: a ridge (`Coef`, `Intercept`) or an RBF kernel ridge (`KernelX`,
// `Dual`, `Mu`, `Gamma`) over the unit vector, optionally extended with standardised text-derived inputs scaled by
// `Scale`. `Offsets` are the 80% interval offsets added to a score.
public class RegressionHead {
    public let Form string
    public let Extended bool
    public let Coef[]?float64
    public let Intercept float64?
    public let KernelX[]?[]float64
    public let Dual[]?float64
    public let Mu float64?
    public let Gamma float64?
    public let ExtraMean[]?float64
    public let ExtraSd[]?float64
    public let Scale float64?
    public let Inputs[]string
    public let Offsets[]float64
    public let Calibrated bool

    public init(
        form string,
        extended bool,
        coef[]?float64,
        intercept float64?,
        kernelX[]?[]float64,
        dual[]?float64,
        mu float64?,
        gamma float64?,
        extraMean[]?float64,
        extraSd[]?float64,
        scale float64?,
        inputs[]string,
        offsets[]float64,
        calibrated bool
    ) {
        Form = form
        Extended = extended
        Coef = coef
        Intercept = intercept
        KernelX = kernelX
        Dual = dual
        Mu = mu
        Gamma = gamma
        ExtraMean = extraMean
        ExtraSd = extraSd
        Scale = scale
        Inputs = inputs
        Offsets = offsets
        Calibrated = calibrated
    }

    // Scores for unit-normalised `vectors` (and the extra inputs when the head uses them).
    public func Predict(vectors[][]float64, extra[]?[]float64 = nil)[]float64 {
        var x = vectors
        if let mean = ExtraMean, let sd = ExtraSd {
            guard let e = extra else {
                throw ContractError("family_state", "This family needs its text-derived inputs")
            }
            x = RegressionFamily.Design(vectors, e, mean, sd, Scale ?? 1.0)
        }
        if Form == "kernel_ridge" {
            return RegressionFamily.KernelPredict(KernelX!!, Dual!!, Mu!!, Gamma!!, x)
        }
        return RegressionFamily.Predict(Coef!!, Intercept!!, x)
    }

    // Venn `checksum` (plain ridge) or `extended_checksum` (kernel ridge or extra inputs).
    public func Checksum() string {
        if !Extended {
            let values = [Coef!!.Length + 1]float64
            Array.Copy(Coef!!, values, Coef!!.Length)
            values[Coef!!.Length] = Intercept!!
            return Hashing.Sha256Hex(Hashing.Float64Bytes(values))
        }
        using let digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
        for values in ArrayValues() {
            digest.AppendData(Hashing.Float64Bytes(values))
        }
        digest.AppendData(Encoding.UTF8.GetBytes(ScalarsJson()))
        return Convert.ToHexString(digest.GetHashAndReset()).ToLowerInvariant()
    }

    // The present head arrays in Venn HEAD_ARRAYS order (X, dual, coef, extra_mean, extra_sd), X flattened row-major.
    public func ArrayValues() List[[]float64] {
        let r = List[[]float64]()
        if let x = KernelX {
            r.Add(Flatten(x))
        }
        if let d = Dual {
            r.Add(d)
        }
        if let c = Coef {
            r.Add(c)
        }
        if let m = ExtraMean {
            r.Add(m)
        }
        if let s = ExtraSd {
            r.Add(s)
        }
        return r
    }

    private func Flatten(rows[][]float64)[]float64 {
        if rows.Length == 0 {
            return []float64{}
        }
        let w = rows[0].Length
        let r = [rows.Length * w]float64
        for i in 0 ... rows.Length {
            OperationScope.Check()
            Array.Copy(rows[i], 0, r, i * w, w)
        }
        return r
    }

    // Python `json.dumps(HEAD_SCALARS, default=float, sort_keys=True)`.
    public func ScalarsJson() string {
        let sb = StringBuilder()
        sb.Append("{\"calibrated\": ")
        sb.Append(
            if Calibrated {
                "true"
            } else {
                "false"
            }
        )
        sb.Append(", \"form\": \"$Form\", \"gamma\": ")
        sb.Append(Py(Gamma))
        sb.Append(", \"inputs\": [")
        for i in 0 ... Inputs.Length {
            if i > 0 {
                sb.Append(", ")
            }
            sb.Append("\"${Inputs[i]}\"")
        }
        sb.Append("], \"intercept\": ")
        sb.Append(Py(Intercept))
        sb.Append(", \"mu\": ")
        sb.Append(Py(Mu))
        sb.Append(", \"offsets\": [")
        sb.Append(CanonicalJson.PythonFloat(Offsets[0]))
        sb.Append(", ")
        sb.Append(CanonicalJson.PythonFloat(Offsets[1]))
        sb.Append("], \"scale\": ")
        sb.Append(Py(Scale))
        sb.Append("}")
        return sb.ToString()
    }

    private func Py(v float64?) string {
        if let x = v {
            return CanonicalJson.PythonFloat(x)
        }
        return "null"
    }

    public func ScalarsToJson() JsonObject {
        let o = JsonObject()
        o["form"] = Form
        o["mu"] = Mu
        o["gamma"] = Gamma
        o["intercept"] = Intercept
        o["scale"] = Scale
        o["inputs"] = Js.FromStrings(Inputs)
        o["offsets"] = Js.FromVector64(Offsets)
        o["calibrated"] = Calibrated
        return o
    }
}

// A numeric family (Venn `objective=regress`): ridge or RBF kernel ridge from unit vectors (plus optional text-derived
// inputs) to a target, with an 80% interval from residual quantiles.
public class RegressionFamily : IRegressionFamily {
    private let name string
    private let tag VectorTag
    private let report JsonObject
    private var provenance string = "caller"
    private var verifiedIdentity string? = nil

    public let Head RegressionHead

    public init(name string, tag VectorTag, head RegressionHead, report JsonObject) {
        this.name = name
        this.tag = tag
        this.Head = head
        this.report = FamilyIdentity.UnverifiedReport(report)
    }

    public prop Name string -> name
    public prop Objective string -> "regress"
    public prop Form string -> Head.Form
    public prop Tag VectorTag -> tag
    public prop Report JsonObject -> report
    internal prop Provenance string -> provenance
    internal prop VerifiedIdentity string? -> verifiedIdentity

    internal func MarkFitted() {
        provenance = "fitted"
        verifiedIdentity = Identity
    }

    internal func MarkLoaded() {
        provenance = if FamilyIdentity.HasProvenance(report) {
            "fitted"
        } else {
            "legacy"
        }
        verifiedIdentity = Identity
    }
    public prop Identity string? -> FamilyIdentity.FromManifest(Manifest(nil), report)
    public prop TextOnly bool -> Head.Inputs.Length > 0
    public prop Inputs[]string -> Head.Inputs

    // Venn `regression_answers`: rows are normalised to unit length first; text-only families need the texts.
    public func Answers(values[][]float32, texts[]?string)[]JsonObject {
        if TextOnly && texts == nil {
            throw ContractError(
                "family_state",
                "This family answers from text; send the text so Venn can embed it with the family's prompt"
            )
        }
        let rows = [values.Length][]float64
        for i in 0 ... values.Length {
            OperationScope.Check()
            if values[i].Length != tag.Dimensions {
                throw ContractError("family_state", "Vectors do not match the family's profile")
            }
            rows[i] = VectorMath.ToFloat64(values[i])
        }
        var extra[]?[]float64 = nil
        if TextOnly {
            let t = texts!!
            if t.Length != values.Length {
                throw ContractError("family_state", "Send one text per vector")
            }
            extra = InputFeatures(t, Head.Inputs)
        }
        let scores = Head.Predict(FamilyArrays.UnitRows(rows), extra)
        let r = [scores.Length]JsonObject
        for i in 0 ... scores.Length {
            let o = JsonObject()
            o["score"] = scores[i]
            o["interval"] = Js.FromVector64([]float64{scores[i] + Head.Offsets[0], scores[i] + Head.Offsets[1]})
            o["interval_level"] = Level
            o["calibrated"] = Head.Calibrated
            o["source"] = "family_head"
            r[i] = o
        }
        return r
    }

    // Writes `<basePath>.regression.f64` (the head arrays as little-endian float64) and returns the manifest fields.
    public func Save(basePath string) JsonObject {
        FamilyIdentity.RequireVerifiedProvenance(this, verifiedIdentity)
        let manifest = Manifest(basePath)
        FamilyIdentity.AddProvenance(manifest, this)
        return manifest
    }

    private func Manifest(basePath string?) JsonObject {
        let arrays = JsonArray()
        let values = List[float64]()
        if Head.Extended {
            if let x = Head.KernelX {
                Js.Add(
                    arrays,
                    Shape(
                        "X",
                        x.Length,
                        if x.Length > 0 {
                            x[0].Length
                        } else {
                            0
                        }
                    )
                )
            }
            if let d = Head.Dual {
                Js.Add(arrays, Shape("dual", d.Length, -1))
            }
            if let c = Head.Coef {
                Js.Add(arrays, Shape("coef", c.Length, -1))
            }
            if let m = Head.ExtraMean {
                Js.Add(arrays, Shape("extra_mean", m.Length, -1))
            }
            if let s = Head.ExtraSd {
                Js.Add(arrays, Shape("extra_sd", s.Length, -1))
            }
            for a in Head.ArrayValues() {
                values.AddRange(a)
            }
        } else {
            Js.Add(arrays, Shape("coef", Head.Coef!!.Length, -1))
            Js.Add(arrays, Shape("intercept", 1, -1))
            values.AddRange(Head.Coef!!)
            values.Add(Head.Intercept!!)
        }
        let weights = JsonObject()
        weights["dtype"] = "float64-le"
        weights["arrays"] = arrays
        var sha = FamilyIdentity.Float64Sha(values.ToArray())
        if let base = basePath {
            let file = base + WeightsSuffix
            weights["file"] = Path.GetFileName(file)
            sha = FamilyArrays.WriteFloat64(file, values.ToArray())
        }
        weights["sha256"] = sha
        let o = JsonObject()
        o["format_version"] = 1
        o["name"] = name
        o["objective"] = "regress"
        o["form"] = Head.Form
        o["tag"] = tag.ToJson()
        o["fields"] = false
        o["extended"] = Head.Extended
        o["prompt"] = "Classification"
        o["inputs"] = Js.FromStrings(Head.Inputs)
        o["text_only"] = TextOnly
        o["head_scalars"] = Head.ScalarsToJson()
        // Venn's plain-ridge checksum covers only coef and intercept; this one guards the interval and flags too.
        o["head_scalars_sha256"] = Hashing.Sha256Hex(Head.ScalarsJson())
        o["weights"] = weights
        o["checksum"] = Head.Checksum()
        o["report"] = report.DeepClone()
        return o
    }

    private func Shape(arrayName string, rows int32, columns int32) JsonObject {
        let o = JsonObject()
        o["name"] = arrayName
        o["shape"] = if columns >= 0 {
            FamilyArrays.Ints([]int32{rows, columns})
        } else {
            FamilyArrays.Ints([]int32{rows})
        }
        return o
    }

    shared {
        public const Level float64 = 0.80
        public const MinCalibrationItems int32 = 500
        public const WeightsSuffix string = ".regression.f64"
        public const CvScheme string = "label-stratified, seeded tiebreak, seed = repeat"
        public const CoverageMethod string = "quantiles from one seeded half, coverage on the other, both ways"

        public prop Alphas[]float64 -> []float64{0.01, 0.1, 1.0, 10.0, 100.0, 1000.0}
        public prop KernelAlphas[]float64 -> []float64{0.01, 0.1, 1.0, 10.0}
        public prop Gammas[]float64 -> []float64{0.5, 1.0, 2.0, 4.0}
        public prop InputScales[]float64 -> []float64{0.03, 0.1, 0.3}
        public prop InputNames[]string -> []string{"log_words", "log_chars"}

        public func Load(manifest JsonObject, basePath string) RegressionFamily {
            if Js.Str(manifest["objective"]) != "regress" {
                throw InvalidDataException("Not a regression family manifest")
            }
            guard let name = Js.Str(manifest["name"]), let form = Js.Str(manifest["form"]), let extended = Js.Bool(
                manifest["extended"]
            ),
            let scalars = Js.Obj(manifest["head_scalars"]), let weights = Js.Obj(manifest["weights"]),
            let arrays = Js.Arr(weights["arrays"]), let offsets = Js.Vector64(scalars["offsets"]),
            let calibrated = Js.Bool(scalars["calibrated"]), let report = Js.Obj(manifest["report"]) else {
                throw InvalidDataException("Incomplete regression family manifest")
            }
            if offsets.Length != 2 || !VectorMath.IsFinite64(offsets) ||
                offsets[0] > offsets[1] ||
                (form != "ridge" && form != "kernel_ridge") {
                throw InvalidDataException("Invalid regression family manifest")
            }
            let inputs = FamilyArrays.Strings(manifest["inputs"])
            let names = List[string]()
            let shapes = List[[]int32]()
            let sizes = List[int32]()
            var total int64 = 0
            for node in arrays {
                guard let entry = Js.Obj(node), let arrayName = Js.Str(entry["name"]), let shapeNode = Js.Arr(
                    entry["shape"]
                ) else {
                    throw InvalidDataException("Invalid regression family array table")
                }
                let shape = [shapeNode.Count]int32
                var size int64 = 1
                var hasZero = false
                var overflow = false
                for i in 0 ... shape.Length {
                    shape[i] = Js.Int(shapeNode[i]) ??
                        throw InvalidDataException("Invalid regression family array table")
                    if shape[i] < 0 {
                        throw InvalidDataException("Invalid regression family array table")
                    }
                    if shape[i] == 0 {
                        hasZero = true
                    } else if !overflow {
                        if size > int64(Int32.MaxValue) / int64(shape[i]) {
                            overflow = true
                        } else {
                            size *= int64(shape[i])
                        }
                    }
                }
                if hasZero {
                    size = 0
                } else if overflow {
                    throw InvalidDataException("Invalid regression family array table")
                }
                if total + size > int64(Int32.MaxValue) {
                    throw InvalidDataException("Invalid regression family array table")
                }
                names.Add(arrayName)
                shapes.Add(shape)
                sizes.Add(int32(size))
                total += size
            }
            let flat = FamilyArrays.ReadFloat64(basePath + WeightsSuffix, int32(total), Js.Str(weights["sha256"]))
            if !VectorMath.IsFinite64(flat) {
                throw InvalidDataException("Regression family weights must be finite")
            }
            var offset = 0
            let found = Dictionary[string, []float64]()
            let rowsOf = Dictionary[string, []int32]()
            for i in 0 ... names.Count {
                let size = sizes[i]
                let part = [size]float64
                Array.Copy(flat, offset, part, 0, size)
                offset += size
                found[names[i]] = part
                rowsOf[names[i]] = shapes[i]
            }
            let tag = FamilyFormats.StoredTag(manifest["tag"])
            var head RegressionHead? = nil
            if extended {
                var kernelX[]?[]float64 = nil
                if found.TryGetValue("X", out let xs) {
                    let shape = rowsOf["X"]
                    if shape.Length != 2 {
                        throw InvalidDataException("Invalid regression family array table")
                    }
                    let rows = [shape[0]][]float64
                    for r in 0 ... shape[0] {
                        rows[r] = [shape[1]]float64
                        Array.Copy(xs, r * shape[1], rows[r], 0, shape[1])
                    }
                    kernelX = rows
                }
                let interceptVal = Js.Num(scalars["intercept"])
                let muVal = Js.Num(scalars["mu"])
                let gammaVal = Js.Num(scalars["gamma"])
                let scaleVal = Js.Num(scalars["scale"])
                if (interceptVal != nil && !Double.IsFinite(interceptVal)) ||
                    (muVal != nil && !Double.IsFinite(muVal)) ||
                    (gammaVal != nil && !Double.IsFinite(gammaVal)) ||
                    (scaleVal != nil && !Double.IsFinite(scaleVal)) {
                    throw InvalidDataException("Regression family scalars must be finite")
                }
                let coef = Optional(found, "coef")
                let dual = Optional(found, "dual")
                let extraMean = Optional(found, "extra_mean")
                let extraSd = Optional(found, "extra_sd")
                let extraCount = if extraMean != nil || extraSd != nil {
                    if extraMean == nil ||
                        extraSd == nil ||
                        extraMean.Length != extraSd.Length ||
                        extraMean.Length != inputs.Length {
                        throw InvalidDataException("Extended regression family has invalid input scaling statistics")
                    }
                    for sd in extraSd {
                        if !(sd > 0.0) {
                            throw InvalidDataException("Extended regression input standard deviations must be positive")
                        }
                    }
                    extraMean.Length
                } else {
                    0
                }
                let expectedWidth = tag.Dimensions + extraCount
                if form == "ridge" {
                    if coef == nil || interceptVal == nil || coef.Length != expectedWidth {
                        throw InvalidDataException("Extended ridge family is missing valid coef or intercept")
                    }
                } else {
                    if kernelX == nil ||
                        dual == nil ||
                        muVal == nil ||
                        gammaVal == nil ||
                        !(gammaVal > 0.0) ||
                        kernelX.Length == 0 ||
                        kernelX.Length != dual.Length ||
                        kernelX[0].Length != expectedWidth {
                        throw InvalidDataException("Kernel ridge family is missing valid X, dual, mu, or gamma")
                    }
                }
                head = RegressionHead(
                    form,
                    true,
                    coef,
                    interceptVal,
                    kernelX,
                    dual,
                    muVal,
                    gammaVal,
                    extraMean,
                    extraSd,
                    scaleVal,
                    inputs,
                    offsets,
                    calibrated
                )
            } else {
                guard let coef = Optional(found, "coef"), let intercept = Optional(found, "intercept") else {
                    throw InvalidDataException("Invalid regression family array table")
                }
                if form != "ridge" || intercept.Length != 1 || coef.Length != tag.Dimensions {
                    throw InvalidDataException("Invalid regression family weights or dimensions")
                }
                head = RegressionHead(
                    form,
                    false,
                    coef,
                    intercept[0],
                    nil,
                    nil,
                    nil,
                    nil,
                    nil,
                    nil,
                    nil,
                    inputs,
                    offsets,
                    calibrated
                )
            }
            let h = head
            if Js.Str(manifest["checksum"]) != h.Checksum() || Js.Str(
                manifest["head_scalars_sha256"]
            ) != Hashing.Sha256Hex(h.ScalarsJson()) {
                throw InvalidDataException("Regression family checksum mismatch")
            }
            let family = RegressionFamily(name, tag, h, report.DeepClone().AsObject())
            FamilyIdentity.Verify(manifest, family)
            family.MarkLoaded()
            return family
        }

        private func Optional(found Dictionary[string, []float64], key string)[]?float64 {
            if found.TryGetValue(key, out let v) {
                return v
            }
            return nil
        }

        // Extra numeric inputs computed from text: log word count and log character (code point) count.
        public func InputFeatures(texts[]string, names[]string)[][]float64 {
            let r = [texts.Length][]float64
            for i in 0 ... texts.Length {
                OperationScope.Check()
                r[i] = [names.Length]float64
            }
            for j in 0 ... names.Length {
                for i in 0 ... texts.Length {
                    let t = texts[i]
                    r[i][j] = switch names[j] {
                        case "log_words": Math.Log(float64(Math.Max(WordCount(t), 1)))
                        case "log_chars": Math.Log(float64(Math.Max(CodePoints(t), 1)))
                        default: throw ContractError(
                            "family_inputs",
                            "Unknown input '${names[j]}'; use log_words, log_chars"
                        )
                    }
                }
            }
            return r
        }

        private func WordCount(t string) int32 {
            var count = 0
            var inWord = false
            for ch in t {
                if Char.IsWhiteSpace(ch) {
                    inWord = false
                } else if !inWord {
                    inWord = true
                    count += 1
                }
            }
            return count
        }

        private func CodePoints(t string) int32 {
            var count = 0
            for _ in t.EnumerateRunes() {
                count += 1
            }
            return count
        }

        // The head's inputs: the vector, plus standardised extra inputs multiplied by `scale`.
        public func Design(vectors[][]float64, extra[][]float64, mean[]float64, sd[]float64, scale float64)[][]float64 {
            let r = [vectors.Length][]float64
            for i in 0 ... vectors.Length {
                OperationScope.Check()
                let d = vectors[i].Length
                r[i] = [d + mean.Length]float64
                Array.Copy(vectors[i], r[i], d)
                for j in 0 ... mean.Length {
                    r[i][d + j] = scale * (extra[i][j] - mean[j]) / sd[j]
                }
            }
            return r
        }

        // Column mean and population std + 1e-9 of the extra inputs.
        public func ExtraStats(extra[][]float64)([]float64, []float64) {
            let w = extra[0].Length
            let mean = [w]float64
            let sd = [w]float64
            let column = [extra.Length]float64
            for j in 0 ... w {
                for i in 0 ... extra.Length {
                    column[i] = extra[i][j]
                }
                mean[j] = Prob.Mean(column)
                sd[j] = Prob.Std(column) + 1e-9
            }
            return (mean, sd)
        }

        // Rows sorted by target with a seeded tiebreak, dealt round robin into k sorted folds.
        public func StratifiedFolds(target[]float64, k int32, seed int64)[][]int32 {
            let order = TargetOrder(target, seed)
            let r = [k][]int32
            for f in 0 ... k {
                let rows = List[int32]()
                var i = f
                while i < order.Length {
                    rows.Add(order[i])
                    i += k
                }
                rows.Sort()
                r[f] = rows.ToArray()
            }
            return r
        }

        // 60/20/20 by target: rows sorted by target with a seeded tiebreak, positions dealt 3:1:1.
        public func DefaultSplit(target[]float64, seed int64) FamilySplit {
            let order = TargetOrder(target, seed)
            let parts = []List[int32]{List[int32](), List[int32](), List[int32]()}
            for i in 0 ... order.Length {
                let slot = i % 5
                let part = if slot < 3 {
                    parts[0]
                } else if slot == 3 {
                    parts[1]
                } else {
                    parts[2]
                }
                part.Add(order[i])
            }
            for p in parts {
                p.Sort()
            }
            return FamilySplit(parts[0].ToArray(), parts[1].ToArray(), parts[2].ToArray())
        }

        private func TargetOrder(target[]float64, seed int64)[]int32 {
            let rng = Rng(seed)
            let tiebreak = [target.Length]float64
            for i in 0 ... tiebreak.Length {
                tiebreak[i] = rng.NextDouble()
            }
            let order = FamilyArrays.Range(target.Length)
            Array.Sort(
                order,
                (a, b) -> {
                    let c = target[a].CompareTo(target[b])
                    return if c != 0 {
                        c
                    } else {
                        tiebreak[a].CompareTo(tiebreak[b])
                    }
                }
            )
            return order
        }

        // Closed-form ridge with an unpenalised intercept: centre X and y, solve (Xc'Xc + alpha I) w = Xc'yc.
        public func FitRidge(
            x[][]float64,
            y[]float64,
            alpha float64,
            cancellationToken CancellationToken = default(CancellationToken)
        )([]float64, float64) {
            using let operation = OperationScope.Enter(cancellationToken)
            if !Double.IsFinite(alpha) || alpha <= 0 {
                throw ContractError("family_grid", "Ridge alpha must be finite and positive")
            }
            let primal = x[0].Length <= x.Length
            let (xMean, yMean, gram, rhs) = Centered(x, y, primal)
            let coef = if primal {
                PrimalRidge(x, y, xMean, yMean, gram, rhs, alpha)
            } else {
                DualRidge(x, y, xMean, yMean, alpha)
            }
            return (coef, RidgeIntercept(xMean, yMean, coef))
        }

        private func PrimalRidge(
            x[][]float64,
            y[]float64,
            mean[]float64,
            yMean float64,
            gram[]float64,
            rhs[]float64,
            alpha float64
        )[]float64 {
            let d = mean.Length
            var trace = 0.0
            for i in 0 ... d {
                trace += gram[i * d + i]
            }
            if WeakRidgePenalty(alpha, trace) {
                return ColumnSvdRidge(x, y, mean, yMean, alpha)
            }
            var coef[]float64 = []float64{}
            try {
                coef = SolveRidge(gram, rhs, d, alpha)
            } catch (e InvalidOperationException) {
                return ColumnSvdRidge(x, y, mean, yMean, alpha)
            }
            for value in coef {
                if !Double.IsFinite(value) {
                    return ColumnSvdRidge(x, y, mean, yMean, alpha)
                }
            }
            return coef
        }

        // One-sided Jacobi SVD of Xc (n x d, d <= n), rotating its columns and right singular vectors together.
        private func ColumnSvdRidge(x[][]float64, y[]float64, mean[]float64, yMean float64, alpha float64)[]float64 {
            let (cols, v, yc, colRankSq) = OrthogonalizeRidgeColumns(x, y, mean, yMean)
            return SolveOrthogonalRidgeColumns(cols, v, yc, alpha, colRankSq)
        }

        private func OrthogonalizeRidgeColumns(x[][]float64, y[]float64, mean[]float64, yMean float64)(
            [][]float64,
            [][]float64,
            []float64,
            []float64
        ) {
            let n = x.Length
            let d = mean.Length
            let cols = [d][]float64
            let v = [d][]float64
            let scaleSq = [d]float64
            for j in 0 ... d {
                OperationScope.Check()
                cols[j] = [n]float64
                for i in 0 ... n {
                    cols[j][i] = x[i][j] - mean[j]
                }
                scaleSq[j] = VectorMath.Dot64(cols[j], cols[j])
                v[j] = [d]float64
                v[j][j] = 1.0
            }
            let yc = [n]float64
            for i in 0 ... n {
                yc[i] = y[i] - yMean
            }
            let eps = 2.220446049250313e-16
            let tolerance = eps * float64(Math.Max(n, d))
            let tolSq = tolerance * tolerance
            var converged = false
            for sweep in 0 ... 64 {
                var changed = false
                for p in 0 ... d {
                    for q in p + 1 ... d {
                        OperationScope.Check()
                        let aa = VectorMath.Dot64(cols[p], cols[p])
                        let bb = VectorMath.Dot64(cols[q], cols[q])
                        if aa <= scaleSq[p] * tolSq || bb <= scaleSq[q] * tolSq {
                            continue
                        }
                        let ab = CompensatedDot64(cols[p], cols[q])
                        if Math.Abs(ab) <= 8.0 * Math.Max(1.0, Math.Sqrt(float64(n))) * eps * Math.Sqrt(aa) *
                        Math.Sqrt(bb) {
                            continue
                        }
                        let tau = (bb - aa) / (2 * ab)
                        let magnitude = Math.Abs(tau)
                        let t = if magnitude > 1 {
                            Math.CopySign(1 / magnitude, tau) / (1 + Math.Sqrt(1 + 1 / (magnitude * magnitude)))
                        } else {
                            Math.CopySign(1.0, tau) / (magnitude + Math.Sqrt(1 + tau * tau))
                        }
                        let c = 1 / Math.Sqrt(1 + t * t)
                        let s = c * t
                        let sp = scaleSq[p]
                        let sq = scaleSq[q]
                        scaleSq[p] = c * c * sp + s * s * sq
                        scaleSq[q] = s * s * sp + c * c * sq
                        for i in 0 ... n {
                            let a = cols[p][i]
                            let b = cols[q][i]
                            cols[p][i] = c * a - s * b
                            cols[q][i] = s * a + c * b
                        }
                        for j in 0 ... d {
                            let a = v[p][j]
                            let b = v[q][j]
                            v[p][j] = c * a - s * b
                            v[q][j] = s * a + c * b
                        }
                        changed = true
                    }
                }
                if !changed {
                    converged = true
                    break
                }
            }
            if !converged {
                throw InvalidOperationException("Ridge SVD did not converge")
            }
            let colRankSq = [d]float64
            for j in 0 ... d {
                colRankSq[j] = scaleSq[j] * tolSq
            }
            return (cols, v, yc, colRankSq)
        }

        private func CompensatedDot64(a[]float64, b[]float64) float64 {
            var sum = 0.0
            var comp = 0.0
            for i in 0 ... a.Length {
                let prod = a[i] * b[i]
                let t = sum + prod
                if Math.Abs(sum) >= Math.Abs(prod) {
                    comp += (sum - t) + prod
                } else {
                    comp += (prod - t) + sum
                }
                sum = t
            }
            return sum + comp
        }

        private func SolveOrthogonalRidgeColumns(
            cols[][]float64,
            v[][]float64,
            yc[]float64,
            alpha float64,
            colRankSq[]float64
        )[]float64 {
            let d = cols.Length
            let coef = [d]float64
            for j in 0 ... d {
                OperationScope.Check()
                let squared = VectorMath.Dot64(cols[j], cols[j])
                if squared <= colRankSq[j] {
                    continue
                }
                let gain = VectorMath.Dot64(cols[j], yc) / (squared + alpha)
                for k in 0 ... d {
                    coef[k] += v[j][k] * gain
                }
            }
            return coef
        }

        private func DualRidge(x[][]float64, y[]float64, mean[]float64, yMean float64, alpha float64)[]float64 {
            let n = x.Length
            let d = mean.Length
            let centered = [n][]float64
            let rhs = [n]float64
            for i in 0 ... n {
                OperationScope.Check()
                centered[i] = [d]float64
                rhs[i] = y[i] - yMean
                for j in 0 ... d {
                    centered[i][j] = x[i][j] - mean[j]
                }
            }
            let kernel = [n * n]float64
            var trace = 0.0
            for i in 0 ... n {
                OperationScope.Check()
                for j in 0 ... i + 1 {
                    let value = VectorMath.Dot64(centered[i], centered[j])
                    kernel[i * n + j] = value
                    kernel[j * n + i] = value
                }
                trace += kernel[i * n + i]
            }
            // Normal equations lose the small penalty (and amplify null-space roundoff) at this scale.
            if WeakRidgePenalty(alpha, trace) {
                return RowSvdRidge(centered, rhs, alpha, trace)
            }
            for i in 0 ... n {
                kernel[i * n + i] += alpha
            }
            var dual[]float64 = []float64{}
            try {
                dual = Linalg.CholeskySolve(kernel, rhs, n)
            } catch (e InvalidOperationException) {
                return RowSvdRidge(centered, rhs, alpha, trace)
            }
            for value in dual {
                if !Double.IsFinite(value) {
                    return RowSvdRidge(centered, rhs, alpha, trace)
                }
            }
            let coef = [d]float64
            for i in 0 ... n {
                OperationScope.Check()
                for j in 0 ... d {
                    coef[j] += centered[i][j] * dual[i]
                }
            }
            return coef
        }

        private func WeakRidgePenalty(alpha float64, trace float64) bool -> alpha <= Math.Sqrt(
            2.220446049250313e-16
        ) * trace

        // One-sided Jacobi SVD of Xc^T, rotating its columns (our rows) and yc together.
        // Apply sigma/(sigma^2 + alpha) directly, without forming a nearly singular dual inverse.
        private func RowSvdRidge(rows[][]float64, target[]float64, alpha float64, trace float64)[]float64 {
            let rankSquared = OrthogonalizeRidgeRows(rows, target, trace)
            return SolveOrthogonalRidgeRows(rows, target, alpha, rankSquared)
        }

        private func OrthogonalizeRidgeRows(rows[][]float64, target[]float64, trace float64) float64 {
            let n = rows.Length
            let d = rows[0].Length
            let eps = 2.220446049250313e-16
            let tolerance = eps * float64(Math.Max(n, d))
            let rankSquared = trace * tolerance * tolerance
            var converged = false
            for sweep in 0 ... 64 {
                var changed = false
                for p in 0 ... n {
                    for q in p + 1 ... n {
                        OperationScope.Check()
                        let aa = VectorMath.Dot64(rows[p], rows[p])
                        let bb = VectorMath.Dot64(rows[q], rows[q])
                        if aa <= rankSquared || bb <= rankSquared {
                            continue
                        }
                        let ab = VectorMath.Dot64(rows[p], rows[q])
                        if Math.Abs(ab) <= 8 * eps * Math.Sqrt(aa) * Math.Sqrt(bb) {
                            continue
                        }
                        let tau = (bb - aa) / (2 * ab)
                        let magnitude = Math.Abs(tau)
                        let t = if magnitude > 1 {
                            Math.CopySign(1 / magnitude, tau) / (1 + Math.Sqrt(1 + 1 / (magnitude * magnitude)))
                        } else {
                            Math.CopySign(1.0, tau) / (magnitude + Math.Sqrt(1 + tau * tau))
                        }
                        let c = 1 / Math.Sqrt(1 + t * t)
                        let s = c * t
                        for j in 0 ... d {
                            let a = rows[p][j]
                            let b = rows[q][j]
                            rows[p][j] = c * a - s * b
                            rows[q][j] = s * a + c * b
                        }
                        let a = target[p]
                        let b = target[q]
                        target[p] = c * a - s * b
                        target[q] = s * a + c * b
                        changed = true
                    }
                }
                if !changed {
                    converged = true
                    break
                }
            }
            if !converged {
                throw InvalidOperationException("Ridge SVD did not converge")
            }
            return rankSquared
        }

        private func SolveOrthogonalRidgeRows(
            rows[][]float64,
            target[]float64,
            alpha float64,
            rankSquared float64
        )[]float64 {
            let n = rows.Length
            let d = rows[0].Length
            let coef = [d]float64
            for i in 0 ... n {
                OperationScope.Check()
                let squared = VectorMath.Dot64(rows[i], rows[i])
                // Discard only numerically unresolved singular directions, not small positive ridge penalties.
                if squared <= rankSquared {
                    continue
                }
                let gain = target[i] / (squared + alpha)
                for j in 0 ... d {
                    coef[j] += rows[i][j] * gain
                }
            }
            return coef
        }

        private func RidgeIntercept(xMean[]float64, yMean float64, coef[]float64) float64 -> yMean - VectorMath.Dot64(
            xMean,
            coef
        )

        private func SolveRidge(gram[]float64, rhs[]float64, d int32, alpha float64)[]float64 {
            let a = [gram.Length]float64
            Array.Copy(gram, a, gram.Length)
            for i in 0 ... d {
                a[i * d + i] += alpha
            }
            return Linalg.CholeskySolve(a, rhs, d)
        }

        // Column means, target mean, Xc'Xc (row-major d×d) and Xc'yc.
        private func Centered(x[][]float64, y[]float64, includeGram bool = true)(
            []float64,
            float64,
            []float64,
            []float64
        ) {
            let n = x.Length
            let d = x[0].Length
            let xMean = [d]float64
            for row in x {
                OperationScope.Check()
                for j in 0 ... d {
                    xMean[j] += row[j]
                }
            }
            for j in 0 ... d {
                xMean[j] /= float64(n)
            }
            let yMean = Prob.Mean(y)
            if !includeGram {
                return (xMean, yMean, []float64{}, []float64{})
            }
            let gram = [d * d]float64
            let rhs = [d]float64
            let c = [d]float64
            for i in 0 ... n {
                OperationScope.Check()
                for j in 0 ... d {
                    c[j] = x[i][j] - xMean[j]
                }
                let yc = y[i] - yMean
                for a in 0 ... d {
                    let ca = c[a]
                    rhs[a] += ca * yc
                    if ca == 0.0 {
                        continue
                    }
                    let off = a * d
                    for b in a ... d {
                        gram[off + b] += ca * c[b]
                    }
                }
            }
            for a in 0 ... d {
                for b in 0 ... a {
                    gram[a * d + b] = gram[b * d + a]
                }
            }
            return (xMean, yMean, gram, rhs)
        }

        public func Predict(coef[]float64, intercept float64, x[][]float64)[]float64 {
            let r = [x.Length]float64
            for i in 0 ... x.Length {
                OperationScope.Check()
                r[i] = VectorMath.Dot64(x[i], coef) + intercept
            }
            return r
        }

        // exp(-gamma · max(|a|² + |b|² - 2a·b, 0)).
        public func Rbf(a[][]float64, b[][]float64, gamma float64)[][]float64 {
            if Object.ReferenceEquals(a, b) {
                let n = a.Length
                let norms = [n]float64
                for i in 0 ... n {
                    norms[i] = VectorMath.Dot64(a[i], a[i])
                }
                let r = [n][]float64
                for i in 0 ... n {
                    r[i] = [n]float64
                }
                for i in 0 ... n {
                    if i == 1 {
                        OperationProbe.Reach("kernel")
                    }
                    OperationScope.Check()
                    let aa = norms[i]
                    let rowI = r[i]
                    rowI[i] = 1.0
                    for j in i + 1 ... n {
                        let d2 = Math.Max(aa + norms[j] - 2.0 * VectorMath.Dot64(a[i], a[j]), 0.0)
                        let v = Math.Exp(-gamma * d2)
                        rowI[j] = v
                        r[j][i] = v
                    }
                }
                return r
            }
            let bb = [b.Length]float64
            for j in 0 ... b.Length {
                bb[j] = VectorMath.Dot64(b[j], b[j])
            }
            let r = [a.Length][]float64
            for i in 0 ... a.Length {
                if i == 1 {
                    OperationProbe.Reach("kernel")
                }
                OperationScope.Check()
                let aa = VectorMath.Dot64(a[i], a[i])
                let row = [b.Length]float64
                for j in 0 ... b.Length {
                    row[j] = Math.Exp(-gamma * Math.Max(aa + bb[j] - 2.0 * VectorMath.Dot64(a[i], b[j]), 0.0))
                }
                r[i] = row
            }
            return r
        }

        private func SquaredDistancesSelf(a[][]float64)[][]float64 {
            let n = a.Length
            let norms = [n]float64
            for i in 0 ... n {
                norms[i] = VectorMath.Dot64(a[i], a[i])
            }
            let dist = [n][]float64
            for i in 0 ... n {
                dist[i] = [n]float64
            }
            for i in 0 ... n {
                if i == 1 {
                    OperationProbe.Reach("kernel")
                }
                OperationScope.Check()
                let aa = norms[i]
                let rowI = dist[i]
                rowI[i] = 0.0
                for j in i + 1 ... n {
                    let d2 = Math.Max(aa + norms[j] - 2.0 * VectorMath.Dot64(a[i], a[j]), 0.0)
                    rowI[j] = d2
                    dist[j][i] = d2
                }
            }
            return dist
        }

        private func SquaredDistances(a[][]float64, b[][]float64)[][]float64 {
            let bb = [b.Length]float64
            for j in 0 ... b.Length {
                bb[j] = VectorMath.Dot64(b[j], b[j])
            }
            let dist = [a.Length][]float64
            for i in 0 ... a.Length {
                if i == 1 {
                    OperationProbe.Reach("kernel")
                }
                OperationScope.Check()
                let aa = VectorMath.Dot64(a[i], a[i])
                let row = [b.Length]float64
                for j in 0 ... b.Length {
                    row[j] = Math.Max(aa + bb[j] - 2.0 * VectorMath.Dot64(a[i], b[j]), 0.0)
                }
                dist[i] = row
            }
            return dist
        }

        private func RbfFromDistances(dist[][]float64, gamma float64)[][]float64 {
            let r = [dist.Length][]float64
            for i in 0 ... dist.Length {
                OperationScope.Check()
                let src = dist[i]
                let row = [src.Length]float64
                for j in 0 ... src.Length {
                    row[j] = Math.Exp(-gamma * src[j])
                }
                r[i] = row
            }
            return r
        }

        // RBF kernel ridge on a centred target: dual weights solve (K + alpha I) a = y - mean(y).
        public func FitKernel(
            x[][]float64,
            y[]float64,
            alpha float64,
            gamma float64,
            cancellationToken CancellationToken = default(CancellationToken)
        )([]float64, float64) {
            using let operation = OperationScope.Enter(cancellationToken)
            if x.Length > 512 {
                throw ContractError("family_examples", "kernel_ridge supports at most 512 examples", 413)
            }
            if !Double.IsFinite(alpha) || alpha <= 0 || !Double.IsFinite(gamma) || gamma <= 0 {
                throw ContractError("family_grid", "Kernel alpha and gamma must be finite and positive")
            }
            return SolveKernel(Rbf(x, x, gamma), y, alpha)
        }

        private func SolveKernel(k[][]float64, y[]float64, alpha float64)([]float64, float64) {
            let n = y.Length
            let mu = Prob.Mean(y)
            let cells = int64(n) * int64(n)
            if cells > int64(Array.MaxLength) {
                throw ContractError("family_examples", "Kernel exceeds the array limit", 413)
            }
            let a = [int32(cells)]float64
            let rhs = [n]float64
            for i in 0 ... n {
                OperationScope.Check()
                Array.Copy(k[i], 0, a, i * n, n)
                a[i * n + i] += alpha
                rhs[i] = y[i] - mu
            }
            return (Linalg.CholeskySolve(a, rhs, n), mu)
        }

        public func KernelPredict(trainX[][]float64, dual[]float64, mu float64, gamma float64, x[][]float64)[]float64 {
            let k = Rbf(x, trainX, gamma)
            let r = [x.Length]float64
            for i in 0 ... x.Length {
                r[i] = VectorMath.Dot64(k[i], dual) + mu
            }
            return r
        }

        public func Rmse(y[]float64, p[]float64) float64 {
            var s = 0.0
            for i in 0 ... y.Length {
                s += (y[i] - p[i]) * (y[i] - p[i])
            }
            return Math.Sqrt(s / float64(y.Length))
        }

        // Rank correlation with average ranks for ties; nil for fewer than three rows or constant ranks.
        public func Spearman(a[]float64, b[]float64) float64? {
            if a.Length < 3 {
                return nil
            }
            let ra = Ranks(a)
            let rb = Ranks(b)
            if Prob.Std(ra) == 0.0 || Prob.Std(rb) == 0.0 {
                return nil
            }
            let ma = Prob.Mean(ra)
            let mb = Prob.Mean(rb)
            var sab = 0.0
            var saa = 0.0
            var sbb = 0.0
            for i in 0 ... ra.Length {
                sab += (ra[i] - ma) * (rb[i] - mb)
                saa += (ra[i] - ma) * (ra[i] - ma)
                sbb += (rb[i] - mb) * (rb[i] - mb)
            }
            return sab / Math.Sqrt(saa * sbb)
        }

        private func Ranks(v[]float64)[]float64 {
            let order = FamilyArrays.Range(v.Length)
            let keys = [v.Length]float64
            Array.Copy(v, keys, v.Length)
            Array.Sort(keys, order)
            let r = [v.Length]float64
            var i = 0
            while i < order.Length {
                var j = i
                while j + 1 < order.Length && keys[j + 1] == keys[i] {
                    j += 1
                }
                let average = float64(i + j) / 2.0
                for t in i ... j + 1 {
                    r[order[t]] = average
                }
                i = j + 1
            }
            return r
        }

        // Wilson score interval at 95% for `successes` out of `n` (n > 0).
        public func Wilson(successes int32, n int32)[]float64 {
            let z = 1.959963984540054
            let p = float64(successes) / float64(n)
            let nf = float64(n)
            let centre = (p + z * z / (2.0 * nf)) / (1.0 + z * z / nf)
            let half = z * Math.Sqrt(p * (1.0 - p) / nf + z * z / (4.0 * nf * nf)) / (1.0 + z * z / nf)
            return []float64{Math.Max(0.0, centre - half), Math.Min(1.0, centre + half)}
        }

        // 80% interval offsets from residual quantiles, with coverage estimated by a seeded two-half swap
        // (coverage and its Wilson interval are nil for fewer than four residuals).
        public func Interval(residuals[]float64, seed int64)([]float64, float64?, []?float64) {
            let loQ = (1.0 - Level) / 2.0
            let hiQ = 1.0 - (1.0 - Level) / 2.0
            let offsets = []float64{Prob.Quantile(residuals, loQ), Prob.Quantile(residuals, hiQ)}
            if residuals.Length < 4 {
                return (offsets, nil, nil)
            }
            let half = Rng(seed).Permutation(residuals.Length)
            let a = half[.. (half.Length / 2)]
            let b = half[(half.Length / 2) ..]
            var hits = 0
            for pass in 0 ... 2 {
                OperationScope.Check()
                let fitRows = if pass == 0 {
                    a
                } else {
                    b
                }
                let testRows = if pass == 0 {
                    b
                } else {
                    a
                }
                let fit = FamilyArrays.Pick64(residuals, fitRows)
                let lo = Prob.Quantile(fit, loQ)
                let hi = Prob.Quantile(fit, hiQ)
                for i in testRows {
                    if residuals[i] >= lo && residuals[i] <= hi {
                        hits += 1
                    }
                }
            }
            return (offsets, float64(hits) / float64(residuals.Length), Wilson(hits, residuals.Length))
        }

        // Mean over repeats of out-of-fold RMSE per alpha; returns (best alpha, table, mean out-of-fold predictions).
        // One decomposition per training fold serves every alpha (equivalent to Venn's SVD shortcut).
        public func ChooseAlpha(
            x[][]float64,
            y[]float64,
            folds int32 = 5,
            repeats int32 = 3,
            alphas[]?float64 = nil,
            cancellationToken CancellationToken = default(CancellationToken)
        )(float64, []float64, []float64) {
            using let operation = OperationScope.Enter(cancellationToken)
            let grid = alphas ?? Alphas
            let n = y.Length
            let oof = [grid.Length][][]float64
            for a in 0 ... grid.Length {
                oof[a] = [repeats][]float64
                for r in 0 ... repeats {
                    oof[a][r] = [n]float64
                }
            }
            for repeat in 0 ... repeats {
                OperationScope.Check()
                for fold in StratifiedFolds(y, folds, int64(repeat)) {
                    OperationScope.Check()
                    let train = FamilyArrays.SetDiff(FamilyArrays.Range(n), fold)
                    let predictions = FoldPredictions(
                        FamilyArrays.Rows(x, train),
                        FamilyArrays.Pick64(y, train),
                        FamilyArrays.Rows(x, fold),
                        grid
                    )
                    for a in 0 ... grid.Length {
                        for i in 0 ... fold.Length {
                            oof[a][repeat][fold[i]] = predictions[a][i]
                        }
                    }
                }
            }
            let table = [grid.Length]float64
            var best = 0
            for a in 0 ... grid.Length {
                var s = 0.0
                for r in 0 ... repeats {
                    s += Rmse(y, oof[a][r])
                }
                table[a] = s / float64(repeats)
                if table[a] < table[best] || (table[a] == table[best] && grid[a] < grid[best]) {
                    best = a
                }
            }
            return (grid[best], table, MeanOverRepeats(oof[best]))
        }

        private func MeanOverRepeats(rows[][]float64)[]float64 {
            let r = [rows[0].Length]float64
            for row in rows {
                OperationScope.Check()
                for i in 0 ... r.Length {
                    r[i] += row[i]
                }
            }
            for i in 0 ... r.Length {
                r[i] /= float64(rows.Length)
            }
            return r
        }

        // Ridge predictions on `test` for every alpha from one spectral decomposition of the centred training rows
        // (primal d×d Gram when d ≤ m, otherwise the m×m kernel).
        private func FoldPredictions(train[][]float64, y[]float64, test[][]float64, alphas[]float64)[][]float64 {
            let m = train.Length
            let d = train[0].Length
            let (xMean, yMean, gram, xty) = Centered(train, y, d <= m)
            let tc = [test.Length][]float64
            for t in 0 ... test.Length {
                OperationScope.Check()
                tc[t] = [d]float64
                for j in 0 ... d {
                    tc[t][j] = test[t][j] - xMean[j]
                }
            }
            var size = d
            var values[]float64 = []float64{}
            var vectors[]float64 = []float64{}
            var r[]float64 = []float64{}
            // projected[t][j]: the test row in the eigenbasis.
            let projected = [test.Length][]float64
            if d <= m {
                var trace = 0.0
                for i in 0 ... d {
                    trace += gram[i * d + i]
                }
                var smallestAlpha = Double.PositiveInfinity
                for alpha in alphas {
                    smallestAlpha = Math.Min(smallestAlpha, alpha)
                }
                if WeakRidgePenalty(smallestAlpha, trace) {
                    let (cols, v, yc, colRankSq) = OrthogonalizeRidgeColumns(train, y, xMean, yMean)
                    let stable = [alphas.Length][]float64
                    for a in 0 ... alphas.Length {
                        let coef = SolveOrthogonalRidgeColumns(cols, v, yc, alphas[a], colRankSq)
                        stable[a] = Predict(coef, yMean, tc)
                    }
                    return stable
                }
                let (ev, evec) = Linalg.SymmetricEigen(gram, d)
                values = ev
                vectors = evec
                r = [d]float64
                for j in 0 ... d {
                    var s = 0.0
                    for i in 0 ... d {
                        s += vectors[i * d + j] * xty[i]
                    }
                    r[j] = s
                }
                for t in 0 ... test.Length {
                    if t == 1 {
                        OperationProbe.Reach("ridge")
                    }
                    OperationScope.Check()
                    projected[t] = [d]float64
                    for i in 0 ... d {
                        let v = tc[t][i]
                        if v == 0.0 {
                            continue
                        }
                        let off = i * d
                        for j in 0 ... d {
                            projected[t][j] += v * vectors[off + j]
                        }
                    }
                }
            } else {
                size = m
                let xc = [m][]float64
                for i in 0 ... m {
                    OperationScope.Check()
                    xc[i] = [d]float64
                    for j in 0 ... d {
                        xc[i][j] = train[i][j] - xMean[j]
                    }
                }
                let k = [m * m]float64
                var trace = 0.0
                for i in 0 ... m {
                    OperationScope.Check()
                    for j in 0 ... i + 1 {
                        let v = VectorMath.Dot64(xc[i], xc[j])
                        k[i * m + j] = v
                        k[j * m + i] = v
                    }
                    trace += k[i * m + i]
                }
                var smallestAlpha = Double.PositiveInfinity
                for alpha in alphas {
                    smallestAlpha = Math.Min(smallestAlpha, alpha)
                }
                if WeakRidgePenalty(smallestAlpha, trace) {
                    let yc = [m]float64
                    for i in 0 ... m {
                        yc[i] = y[i] - yMean
                    }
                    let rankSquared = OrthogonalizeRidgeRows(xc, yc, trace)
                    let stable = [alphas.Length][]float64
                    for a in 0 ... alphas.Length {
                        let coef = SolveOrthogonalRidgeRows(xc, yc, alphas[a], rankSquared)
                        stable[a] = Predict(coef, yMean, tc)
                    }
                    return stable
                }
                let (ev, evec) = Linalg.SymmetricEigen(k, m)
                values = ev
                vectors = evec
                r = [m]float64
                for j in 0 ... m {
                    var s = 0.0
                    for i in 0 ... m {
                        s += vectors[i * m + j] * (y[i] - yMean)
                    }
                    r[j] = s
                }
                for t in 0 ... test.Length {
                    OperationScope.Check()
                    projected[t] = [m]float64
                    for i in 0 ... m {
                        let kt = VectorMath.Dot64(tc[t], xc[i])
                        let off = i * m
                        for j in 0 ... m {
                            projected[t][j] += kt * vectors[off + j]
                        }
                    }
                }
            }
            let result = [alphas.Length][]float64
            for a in 0 ... alphas.Length {
                result[a] = [test.Length]float64
                for t in 0 ... test.Length {
                    var s = 0.0
                    for j in 0 ... size {
                        let pj = projected[t][j]
                        let rj = r[j]
                        if pj == 0.0 || rj == 0.0 {
                            continue
                        }
                        let denom = Math.Max(values[j], 0.0) + alphas[a]
                        let prod = pj * rj
                        if Double.IsFinite(prod) && prod != 0.0 {
                            s += prod / denom
                        } else {
                            let w = rj / denom
                            if Double.IsFinite(w) {
                                s += pj * w
                            } else {
                                s += (pj / denom) * rj
                            }
                        }
                    }
                    result[a][t] = s + yMean
                }
            }
            return result
        }

        // Joint choice of (input scale, alpha, gamma) by mean out-of-fold RMSE over repeats. Keys hold nil for an
        // unused scale or gamma. Returns (best key, keys, table, mean out-of-fold predictions).
        public func ChooseExtended(
            vectors[][]float64,
            extra[]?[]float64,
            y[]float64,
            form string,
            folds int32 = 5,
            repeats int32 = 3,
            alphas[]?float64 = nil,
            gammas[]?float64 = nil,
            scales[]?float64 = nil,
            cancellationToken CancellationToken = default(CancellationToken)
        )([]float64?, List[[]float64?], []float64, []float64) {
            using let operation = OperationScope.Enter(cancellationToken)
            let kernel = form == "kernel_ridge"
            let alphaGrid = NonEmpty(alphas) ??
                (
                if kernel {
                    KernelAlphas
                } else {
                    Alphas
                }
            )
            let gammaGrid = if kernel {
                Nullables(NonEmpty(gammas) ?? Gammas)
            } else {
                []float64? {nil}
            }
            let scaleGrid = if extra != nil {
                Nullables(NonEmpty(scales) ?? InputScales)
            } else {
                []float64? {nil}
            }
            let keys = List[[]float64?]()
            for s in scaleGrid {
                OperationScope.Check()
                for a in alphaGrid {
                    for g in gammaGrid {
                        keys.Add([]float64? {s, a, g})
                    }
                }
            }
            let n = y.Length
            let oof = [keys.Count][][]float64
            for key in 0 ... keys.Count {
                OperationScope.Check()
                oof[key] = [repeats][]float64
                for r in 0 ... repeats {
                    oof[key][r] = [n]float64
                }
            }
            for repeat in 0 ... repeats {
                OperationScope.Check()
                for fold in StratifiedFolds(y, folds, int64(repeat)) {
                    OperationScope.Check()
                    let train = FamilyArrays.SetDiff(FamilyArrays.Range(n), fold)
                    let yTrain = FamilyArrays.Pick64(y, train)
                    var mean[]float64 = []float64{}
                    var sd[]float64 = []float64{}
                    if let e = extra {
                        let (em, es) = ExtraStats(FamilyArrays.Rows(e, train))
                        mean = em
                        sd = es
                    }
                    for si in 0 ... scaleGrid.Length {
                        var xtr = FamilyArrays.Rows(vectors, train)
                        var xte = FamilyArrays.Rows(vectors, fold)
                        if let e = extra {
                            let scale = scaleGrid[si] ?? 1.0
                            xtr = Design(xtr, FamilyArrays.Rows(e, train), mean, sd, scale)
                            xte = Design(xte, FamilyArrays.Rows(e, fold), mean, sd, scale)
                        }
                        if kernel {
                            let dTrain = SquaredDistancesSelf(xtr)
                            let dTest = SquaredDistances(xte, xtr)
                            for gi in 0 ... gammaGrid.Length {
                                let gamma = gammaGrid[gi] ?? 1.0
                                let kTrain = RbfFromDistances(dTrain, gamma)
                                let kTest = RbfFromDistances(dTest, gamma)
                                for ai in 0 ... alphaGrid.Length {
                                    let (dual, mu) = SolveKernel(kTrain, yTrain, alphaGrid[ai])
                                    let target = oof[(si * alphaGrid.Length + ai) * gammaGrid.Length + gi][repeat]
                                    for i in 0 ... fold.Length {
                                        target[fold[i]] = VectorMath.Dot64(kTest[i], dual) + mu
                                    }
                                }
                            }
                        } else {
                            let predicted = FoldPredictions(xtr, yTrain, xte, alphaGrid)
                            for ai in 0 ... alphaGrid.Length {
                                let target = oof[(si * alphaGrid.Length + ai) * gammaGrid.Length][repeat]
                                let row = predicted[ai]
                                for i in 0 ... fold.Length {
                                    target[fold[i]] = row[i]
                                }
                            }
                        }
                    }
                }
            }
            let table = [keys.Count]float64
            var best = 0
            for key in 0 ... keys.Count {
                var s = 0.0
                for r in 0 ... repeats {
                    s += Rmse(y, oof[key][r])
                }
                table[key] = s / float64(repeats)
                if table[key] < table[best] || (table[key] == table[best] && KeyLess(keys[key], keys[best])) {
                    best = key
                }
            }
            return (keys[best], keys, table, MeanOverRepeats(oof[best]))
        }

        private func NonEmpty(values[]?float64)[]?float64 {
            if let v = values && v.Length > 0 {
                return v
            }
            return nil
        }

        private func Nullables(values[]float64)[]float64? {
            let r = [values.Length]float64?
            for i in 0 ... values.Length {
                OperationScope.Check()
                r[i] = values[i]
            }
            return r
        }

        // Lexicographic order with nil treated as 0.
        private func KeyLess(a[]float64?, b[]float64?) bool {
            for i in 0 ... a.Length {
                let x = a[i] ?? 0.0
                let y = b[i] ?? 0.0
                if x != y {
                    return x < y
                }
            }
            return false
        }

        private func PyJson(v float64?) string {
            if let x = v {
                return CanonicalJson.PythonFloat(x)
            }
            return "null"
        }

        // Fits and reports a regression family (Venn `register` for a plain ridge, `register_extended` for kernel
        // ridge or extra inputs, plus the registration checks of `_register_regression`). Rows are normalised to
        // unit length. `extra` holds one row of `inputNames` features per example (see InputFeatures).
        public func Fit(
            name string,
            tag VectorTag,
            values[][]float64,
            y[]float64,
            form string = "ridge",
            seed int64 = 0,
            split FamilySplit? = nil,
            folds int32 = 5,
            repeats int32 = 3,
            alphas[]?float64 = nil,
            extra[]?[]float64 = nil,
            inputNames[]?string = nil,
            gammas[]?float64 = nil,
            scales[]?float64 = nil,
            cancellationToken CancellationToken = default(CancellationToken),
            minimumReportRows int32 = 500,
            calibrationErrorBar float64 = 0.05
        ) RegressionFamily {
            using let operation = OperationScope.Enter(cancellationToken)
            FamilyMath.CheckCalibrationCriteria(minimumReportRows, calibrationErrorBar)
            let started = Stopwatch.StartNew()
            if name.Length < 1 || name.Length > 128 {
                throw ContractError("family_name", "Family name must contain 1..128 characters")
            }
            if form != "ridge" && form != "kernel_ridge" {
                throw ContractError("family_form", "Regression families support form ridge or kernel_ridge")
            }
            let inputs = inputNames ?? []string{}
            let seen = HashSet[string]()
            for input in inputs {
                if Array.IndexOf(InputNames, input) < 0 || !seen.Add(input) {
                    throw ContractError("family_inputs", "inputs must be distinct names from log_words, log_chars")
                }
            }
            if values.Length < 10 || values.Length > 1000000 {
                throw ContractError("family_examples", "Register 10..1000000 examples")
            }
            if form == "kernel_ridge" && values.Length > 512 {
                throw ContractError("family_examples", "kernel_ridge supports at most 512 examples", 413)
            }
            for grid in[]([]?float64){alphas, gammas, scales} {
                if let entries = grid {
                    if entries.Length < 1 || entries.Length > 32 {
                        throw ContractError("family_grid", "Regression grids must contain 1..32 finite positive values")
                    }
                    for entry in entries {
                        if !Double.IsFinite(entry) || entry <= 0 {
                            throw ContractError(
                                "family_grid",
                                "Regression grids must contain 1..32 finite positive values"
                            )
                        }
                    }
                }
            }
            let alphaCount = alphas?.Length ??
                (
                if form == "kernel_ridge" {
                    KernelAlphas.Length
                } else {
                    Alphas.Length
                }
            )
            let gammaCount = if form == "kernel_ridge" {
                gammas?.Length ?? Gammas.Length
            } else {
                1
            }
            let scaleCount = if extra != nil {
                scales?.Length ?? InputScales.Length
            } else {
                1
            }
            if int64(alphaCount) * int64(gammaCount) * int64(scaleCount) > 256 {
                throw ContractError("family_grid", "Regression grids support at most 256 combined settings")
            }
            if y.Length != values.Length || !FamilyArrays.FiniteRows(values, tag.Dimensions) {
                throw ContractError("family_examples", "Rows must be finite single vectors with finite targets")
            }
            for v in y {
                if !Double.IsFinite(v) {
                    throw ContractError("family_examples", "Rows must be finite single vectors with finite targets")
                }
            }
            if (inputs.Length > 0) != (extra != nil) {
                throw ContractError("family_inputs", "Give extra input rows exactly when inputs are named")
            }
            if let e = extra {
                if e.Length != values.Length || !FamilyArrays.FiniteRows(e, inputs.Length) {
                    throw ContractError("family_inputs", "Give one finite row of named inputs per example")
                }
            }
            if folds < 2 || folds > 20 || repeats < 1 || repeats > 10 {
                throw ContractError("family_cv", "cv needs 2..20 folds and 1..10 repeats")
            }
            let settings = int64(alphaCount) * int64(gammaCount) * int64(scaleCount)
            if settings * int64(folds) * int64(repeats) > 1024 ||
                settings * int64(repeats) * int64(values.Length) > 32000000 {
                throw ContractError(
                    "family_cv",
                    "cv exceeds the budget of 1024 fits or 32000000 prediction cells; reduce rows, grids or repeats",
                    413
                )
            }
            let x = FamilyArrays.UnitRows(values)
            let parts = split ?? DefaultSplit(y, seed)
            let seenRows = HashSet[int32]()
            var overlap = false
            for part in[]([]int32){parts.Train, parts.Selection, parts.Report} {
                for i in part {
                    if i < 0 || i >= y.Length {
                        throw ContractError("family_split", "Split indices are out of range")
                    }
                    if !seenRows.Add(i) {
                        overlap = true
                    }
                }
            }
            let train = parts.Train
            let selection = parts.Selection
            let reportRows = parts.Report
            if train.Length < 10 {
                throw ContractError("family_examples", "The train slice needs at least 10 rows")
            }
            if overlap {
                throw ContractError("family_examples", "Split slices must not share rows")
            }
            let extended = form == "kernel_ridge" || inputs.Length > 0
            let xTrain = FamilyArrays.Rows(x, train)
            let yTrain = FamilyArrays.Pick64(y, train)
            let report = JsonObject()
            report["objective"] = "regress"
            report["form"] = form
            report["seed"] = seed
            report["training_sha256"] = FamilyIdentity.RegressionTraining(values, y, extra)
            report["split_hashes"] = FamilyIdentity.SplitHashes(parts)
            var oof[]float64 = []float64{}
            var coef[]?float64 = nil
            var intercept float64? = nil
            var kernelX[]?[]float64 = nil
            var dual[]?float64 = nil
            var mu float64? = nil
            var gamma float64? = nil
            var extraMean[]?float64 = nil
            var extraSd[]?float64 = nil
            var scale float64? = nil
            if extended {
                var extraTrain[]?[]float64 = nil
                if let e = extra {
                    extraTrain = FamilyArrays.Rows(e, train)
                }
                let (key, keys, table, cvOof) = ChooseExtended(
                    xTrain,
                    extraTrain,
                    yTrain,
                    form,
                    folds,
                    repeats,
                    alphas,
                    gammas,
                    scales
                )
                oof = cvOof
                scale = key[0]
                let alpha = key[1] ?? 0.0
                gamma = key[2]
                var design = xTrain
                if let e = extraTrain {
                    let (m, s) = ExtraStats(e)
                    extraMean = m
                    extraSd = s
                    design = Design(xTrain, e, m, s, scale ?? 1.0)
                }
                if form == "kernel_ridge" {
                    let (d, m) = FitKernel(design, yTrain, alpha, gamma ?? 1.0)
                    kernelX = design
                    dual = d
                    mu = m
                } else {
                    let (c, b) = FitRidge(design, yTrain, alpha)
                    coef = c
                    intercept = b
                }
                report["alpha"] = alpha
                report["gamma"] = gamma
                report["input_scale"] = scale
                report["inputs"] = Js.FromStrings(inputs)
                let bySetting = JsonObject()
                for i in 0 ... keys.Count {
                    OperationScope.Check()
                    bySetting["[${PyJson(keys[i][0])}, ${PyJson(keys[i][1])}, ${PyJson(keys[i][2])}]"] = table[i]
                }
                report["cv_rmse_by_setting"] = bySetting
            } else {
                let (alpha, table, cvOof) = ChooseAlpha(xTrain, yTrain, folds, repeats, alphas)
                oof = cvOof
                let (c, b) = FitRidge(xTrain, yTrain, alpha)
                coef = c
                intercept = b
                report["alpha"] = alpha
                let byAlpha = JsonObject()
                let grid = alphas ?? Alphas
                for i in 0 ... grid.Length {
                    byAlpha[CanonicalJson.PythonFloat(grid[i])] = table[i]
                }
                report["cv_rmse_by_alpha"] = byAlpha
            }
            let cv = JsonObject()
            cv["folds"] = folds
            cv["repeats"] = repeats
            cv["scheme"] = CvScheme
            report["cv"] = cv
            let slices = JsonObject()
            slices["train"] = train.Length
            slices["selection"] = selection.Length
            slices["report"] = reportRows.Length
            report["slices"] = slices
            let provisional = RegressionHead(
                form,
                extended,
                coef,
                intercept,
                kernelX,
                dual,
                mu,
                gamma,
                extraMean,
                extraSd,
                scale,
                inputs,
                []float64{0.0, 0.0},
                false
            )
            let scoreRows = (rows[]int32) -> {
                var e[]?[]float64 = nil
                if let all = extra {
                    e = FamilyArrays.Rows(all, rows)
                }
                return provisional.Predict(FamilyArrays.Rows(x, rows), e)
            }
            if selection.Length > 0 {
                let o = JsonObject()
                o["rmse"] = Rmse(FamilyArrays.Pick64(y, selection), scoreRows(selection))
                report["selection"] = o
            }
            var residuals[]float64 = []float64{}
            var source = ""
            if reportRows.Length > 0 {
                let p = scoreRows(reportRows)
                let truth = FamilyArrays.Pick64(y, reportRows)
                residuals = [p.Length]float64
                var mae = 0.0
                for i in 0 ... p.Length {
                    residuals[i] = truth[i] - p[i]
                    mae += Math.Abs(residuals[i])
                }
                let o = JsonObject()
                o["rmse"] = Rmse(truth, p)
                o["mae"] = mae / float64(p.Length)
                o["spearman"] = Spearman(truth, p)
                report["report"] = o
                source = "report-slice residuals"
            } else {
                residuals = [yTrain.Length]float64
                for i in 0 ... yTrain.Length {
                    residuals[i] = yTrain[i] - oof[i]
                }
                report["report"] = nil
                source = "cross-validated train residuals (no report slice was given)"
            }
            let (offsets, coverage, coverageCi) = Interval(residuals, seed)
            var calibrated = false
            if let ci = coverageCi {
                calibrated = reportRows.Length >= minimumReportRows &&
                    ci[0] >= Level - calibrationErrorBar &&
                    ci[1] <= Level +
                    calibrationErrorBar
            }
            let interval = JsonObject()
            interval["level"] = Level
            interval["offsets"] = Js.FromVector64(offsets)
            interval["source"] = source
            interval["coverage"] = coverage
            interval["coverage_ci95"] = if let ci = coverageCi {
                Js.FromVector64(ci)
            } else {
                let none = JsonArray()
                none.Add(nil)
                none.Add(nil)
                none
            }
            interval["coverage_method"] = CoverageMethod
            report["interval"] = interval
            report["calibration_minimum_report_rows"] = minimumReportRows
            report["calibration_error_bar"] = calibrationErrorBar
            report["calibrated"] = calibrated
            let head = RegressionHead(
                form,
                extended,
                coef,
                intercept,
                kernelX,
                dual,
                mu,
                gamma,
                extraMean,
                extraSd,
                scale,
                inputs,
                offsets,
                calibrated
            )
            report["checksum"] = head.Checksum()
            report["seconds"] = started.Elapsed.TotalSeconds
            let family = RegressionFamily(name, tag, head, report)
            FamilyIdentity.CopyProvenance(report, family.Report)
            family.MarkFitted()
            return family
        }
    }
}
