package Hyperplane

import System

// An invalid request or contract violation. `Code` is machine readable, `Status` is the HTTP status (default 422).
public class ContractError : Exception {
    public let Code string
    public let Status int32

    public init(code string, message string, status int32 = 422) : base(message) {
        Code = code
        Status = status
    }
}
