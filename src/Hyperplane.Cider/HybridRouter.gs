package Hyperplane.Cider

import Cider
import Hyperplane
import System
import System.Collections.Generic
import System.Linq
import System.Threading

public data class RouteOption(Label string, Description string)

public data class HybridRoute(
    Label string,
    VectorAnswer VectorDecision,
    Shortlist[]string,
    FallbackConfidence float64?
) {
    public prop Escalated bool -> FallbackConfidence != nil
}

// Application policy, not a second scorer in the managed core. Neither service is owned.
public class HybridRouter {
    private let vectors DecisionService
    private let fallback DecisionClient
    private let instructions string
    private let options[]RouteOption
    private let limit int32
    public let QuestionRef string

    public init(
        vectors DecisionService,
        fallback DecisionClient,
        instructions string,
        options[]RouteOption,
        shortlistSize int32 = 3,
        family string? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        if options.Length < 2 || options.Length > 256 || shortlistSize < 2 || shortlistSize > 255 {
            throw ArgumentException("Provide 2..256 routes and a shortlist size of 2..255")
        }
        this.vectors = vectors
        this.fallback = fallback
        this.instructions = instructions
        this.options = options[..]
        limit = Math.Min(options.Length, shortlistSize)
        let texts = [options.Length + 1]string
        texts[0] = instructions
        for i in 0 ... options.Length {
            if String.IsNullOrWhiteSpace(options[i].Label) {
                throw ArgumentException("Route labels must not be empty")
            }
            texts[i + 1] = options[i].Description
        }
        let rows = vectors.Embed(texts, cancellationToken)
        let choices = [options.Length]VectorOption
        for i in 0 ... choices.Length {
            choices[i] = VectorOption(options[i].Label, rows[i + 1])
        }
        QuestionRef = vectors.RegisterVectorQuestion(
            rows[0],
            choices,
            family: family,
            requireFamilyScorer: family != nil,
            cancellationToken: cancellationToken
        )
    }

    // The host can retain the original state vector for feedback. A rejected or missing Cider
    // answer never silently becomes the vector winner. No tools are executed.
    public async func RouteAsync(
        text string,
        state[]float32,
        threshold float64,
        cancellationToken CancellationToken = default(CancellationToken)
    ) HybridRoute {
        if String.IsNullOrWhiteSpace(text) || text.Length > DecisionService.MaximumTextLength {
            throw ArgumentException("Provide nonempty text within the reader limit", "text")
        }
        let first = vectors.DecideVector(state, QuestionRef, threshold, cancellationToken)
        let top = Enumerable
            .Range(0, options.Length)
            .OrderByDescending(i -> first.Probabilities[i])
            .Take(limit)
            .ToArray()
        let labels = top.Select(i -> options[i].Label).ToArray()
        if !first.Abstained {
            return HybridRoute(first.Answer, first, labels, nil)
        }
        let candidates = top.Select(i -> ChoiceOption(options[i].Label, options[i].Description)).ToArray()
        let answer = await fallback.DecideChoiceAsync(text, instructions, cancellationToken, candidates)
        cancellationToken.ThrowIfCancellationRequested()
        let label = answer.SelectedChoice
        if String.IsNullOrEmpty(label) || !labels.Contains(label) || !Double.IsFinite(answer.Confidence) {
            throw ContractError("fallback_answer", "The model did not select a shortlisted route", 502)
        }
        return HybridRoute(label, first, labels, answer.Confidence)
    }
}
