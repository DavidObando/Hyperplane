package Hyperplane

import System

// Stored family data may be valid but needs a different runtime configuration; never quarantine it.
public class FamilyCompatibilityException : Exception {
    public init(message string, innerException Exception? = nil) : base(message, innerException) { }
}
