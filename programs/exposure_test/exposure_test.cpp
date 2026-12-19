// exposure_test's MainInputs: the failure exit (every check is in the app)
#include "exposure_test.zgal.h"

#include <cstdlib>
#include <iostream>

Result<exposure_test::MainInputs> exposure_test::mainInputs(VulkanContext&) {
    return MainInputs{
        .fail = [] {
            std::cout.flush();
            std::exit(1);
        },
    };
}
