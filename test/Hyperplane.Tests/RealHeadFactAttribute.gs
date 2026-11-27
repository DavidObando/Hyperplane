package Hyperplane.Tests

import System
import Xunit

public class RealHeadFactAttribute : FactAttribute {
    public init() {
        let directory = Environment.GetEnvironmentVariable("HYPERPLANE_VENN1_DIR")
        if directory == nil || directory.Length == 0 {
            Skip = "Set HYPERPLANE_VENN1_DIR to run real venn-1 head integration tests"
        }
    }
}
