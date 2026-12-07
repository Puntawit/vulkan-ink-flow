# Attribution

- [GLFW 3.4](https://github.com/glfw/glfw/tree/3.4) provides window creation and Vulkan surface integration. It uses the [zlib/libpng license](https://github.com/glfw/glfw/blob/3.4/LICENSE.md).
- The [Vulkan SDK](https://vulkan.lunarg.com/) is installed locally and provides build and validation tools. CMake fetches GLFW during configuration.
- [NumPy](https://numpy.org/doc/stable/license.html) and [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) provide Python arrays and the sparse direct solver. Both use BSD-style licenses and are installed separately.
- The CPU walk-on-boundary estimator was written from the equations in [Sugimoto, Batty, and Hachisuka (2024)](https://arxiv.org/html/2404.16274#S2.SS3) and the [authors' errata](https://rsugimoto.net/VelMCFluidsProject/#errata). The upstream code served as a reference for the corrected signs.
