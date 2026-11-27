package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.Text.Json.Nodes
import Xunit

public class QuestionReaderIdentityTests {
    private func Identity() ReaderIdentity ->
    ReaderIdentity("digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)

    private func Vector() JsonArray -> Js.FromVector([]float32{1, 0, 0, 0, 0, 0, 0, 0})

    private func PureQuestion() JsonObject {
        let q = JsonObject()
        q["type"] = "Choice"
        q["instructions_vec"] = Vector()
        q["instructions"] = "description only"
        let options = JsonArray()
        for label in[]string{"a", "b"} {
            let option = JsonObject()
            option["label"] = label
            option["vector"] = Vector()
            option["text"] = "description $label"
            Js.Add(options, option)
        }
        q["options"] = options
        return q
    }

    private func Request(state JsonNode, questions JsonObject) JsonObject {
        let request = JsonObject()
        request["state"] = state
        request["questions"] = questions
        return request
    }

    @Fact
    public func NativeQuestionsTrackOnlyInputsActuallyEmbedded() {
        let reader = IdentifiedReader(Identity())
        let service = DecisionService(HeadBundle.Heuristic(8), reader)
        let instruction = PureQuestion()
        instruction.Remove("instructions_vec")
        instruction["instructions"] = "topic"
        let option = PureQuestion()
        option["options"]!![1] = JsonValue.Create("b")
        let pure = PureQuestion()
        let questions = JsonObject()
        questions["instruction"] = instruction
        questions["option"] = option
        questions["pure"] = pure
        let response = service.Decide(Request(Vector(), questions))
        Assert.Equal("cpu", Js.Str(response["answers"]!!["instruction"]!!["reader_identity"]!!["backend"]))
        Assert.Equal("cpu", Js.Str(response["answers"]!!["option"]!!["reader_identity"]!!["backend"]))
        Assert.True(Js.IsNull(response["answers"]!!["pure"]!!["reader_identity"]))
        Assert.Equal(2, reader.Calls)

        let untracked = DecisionService(HeadBundle.Heuristic(8), DeterministicEmbedder(8))
        let unknown = JsonObject()
        unknown["q"] = Js.Clone(instruction)
        Assert.True(Js.IsNull(untracked.Decide(Request(Vector(), unknown))["answers"]!!["q"]!!["reader_identity"]))
        let vectorOnly = DecisionService(HeadBundle.Heuristic(8), profile: reader.Profile)
        let vectorQuestions = JsonObject()
        vectorQuestions["q"] = Js.Clone(pure)
        Assert.True(
            Js.IsNull(vectorOnly.Decide(Request(Vector(), vectorQuestions))["answers"]!!["q"]!!["reader_identity"])
        )
        let textQuestions = JsonObject()
        textQuestions["q"] = Js.Clone(instruction)
        Assert.Equal(
            "reader_missing",
            Assert.Throws[ContractError](() -> vectorOnly.Decide(Request(Vector(), textQuestions))).Code
        )
    }

    @Fact
    public func PreparedQuestionAndStreamRetainEmbeddedProvenance() {
        let reader = IdentifiedReader(Identity())
        let service = DecisionService(HeadBundle.Heuristic(8), reader)
        let text = PureQuestion()
        text.Remove("instructions_vec")
        text["instructions"] = "topic"
        let handle = service.RegisterQuestion(text)
        let equivalentVector = PureQuestion()
        equivalentVector["instructions"] = "topic"
        equivalentVector["instructions_vec"] = Js.FromVector(reader.Embed([]string{"topic"})[0])
        let vectorHandle = service.RegisterQuestion(equivalentVector)
        Assert.NotEqual(handle, vectorHandle)
        let questions = JsonObject()
        questions["text"] = Js.Parse("{\"question_ref\":\"$handle\"}")
        questions["vector"] = Js.Parse("{\"question_ref\":\"$vectorHandle\"}")
        let before = reader.Calls
        let answers = service.Decide(Request(Vector(), questions))["answers"]!!
        Assert.Equal("cpu", Js.Str(answers["text"]!!["reader_identity"]!!["backend"]))
        Assert.True(Js.IsNull(answers["vector"]!!["reader_identity"]))
        Assert.Equal(before, reader.Calls)
        let index = service.RegisterIndex(Js.Parse("[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]]"), Js.Parse("[\"a\",\"b\"]"))
        let stream = List[string](service.StreamIndex(index, Js.Parse("{\"question_ref\":\"$handle\"}")!!.AsObject()))
        Assert.Equal("cpu", Js.Str(Js.Parse(stream[0])!!["rows"]!![0]!!["reader_identity"]!!["backend"]))
        let pureStream = List[string](
            service.StreamIndex(index, Js.Parse("{\"question_ref\":\"$vectorHandle\"}")!!.AsObject())
        )
        Assert.True(Js.IsNull(Js.Parse(pureStream[0])!!["rows"]!![0]!!["reader_identity"]))
    }

    @Fact
    public func ApiAndGeometricQuestionInputsReportTheirActualReader() {
        let reader = IdentifiedReader(Identity())
        let service = DecisionService(HeadBundle.Heuristic(8), reader)
        let state = JsonObject()
        state["vector"] = Vector()
        let question = Js.Parse(
            "{\"type\":\"choice\",\"instructions\":\"topic\",\"criteria\":{\"a\":\"first\",\"b\":\"second\"}}"
        )
        let named = JsonObject()
        named["q"] = question
        let request = Request(state, named)
        request["model"] = reader.Profile.Id
        let api = DecisionsApi.Decide(service, request)["answers"]!!["q"]!!
        Assert.Equal("cpu", Js.Str(api["hyperplane"]!!["reader_identity"]!!["backend"]))
        Assert.Equal("cpu", Js.Str(api["venn"]!!["reader_identity"]!!["backend"]))

        let member = Js.Parse("{\"type\":\"SetMembership\",\"members\":{\"texts\":[\"one\",\"two\",\"three\"]}}")
        let geometric = JsonObject()
        geometric["q"] = member
        let answer = service.Decide(Request(Vector(), geometric))["answers"]!!["q"]!!
        Assert.Equal("cpu", Js.Str(answer["reader_identity"]!!["backend"]))

        let populations = Js.Parse("[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0],[0,0,1,0,0,0,0,0]]")!!
        let shift = JsonObject()
        shift["q"] = Js.Parse("{\"type\":\"PopulationShift\",\"batch_b\":{\"texts\":[\"one\",\"two\",\"three\"]}}")
        let shiftAnswer = service.Decide(Request(populations, shift))["answers"]!!["q"]!!
        Assert.Equal("cpu", Js.Str(shiftAnswer["reader_identity"]!!["backend"]))

        let extension = JsonObject()
        extension["q"] = Js.Parse("{\"type\":\"set_membership\",\"set\":{\"texts\":[\"one\",\"two\",\"three\"]}}")
        let apiState = JsonObject()
        apiState["vector"] = Vector()
        let apiRequest = Request(apiState, extension)
        apiRequest["model"] = reader.Profile.Id
        let extensionAnswer = DecisionsApi.Decide(service, apiRequest)["answers"]!!["q"]!!
        Assert.Equal("cpu", Js.Str(extensionAnswer["reader_identity"]!!["backend"]))
        let vectorOnly = DecisionService(HeadBundle.Heuristic(8), profile: reader.Profile)
        let vectorExtension = JsonObject()
        vectorExtension["q"] = Js.Parse(
            "{\"type\":\"set_membership\",\"set\":[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0],[0,0,1,0,0,0,0,0]]}"
        )
        let vectorState = JsonObject()
        vectorState["vector"] = Vector()
        let vectorRequest = Request(vectorState, vectorExtension)
        vectorRequest["model"] = reader.Profile.Id
        let pure = DecisionsApi.Decide(vectorOnly, vectorRequest)["answers"]!!["q"]!!
        Assert.True(Js.IsNull(pure["reader_identity"]))
    }
}
