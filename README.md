# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/makoeppel/qlearn/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                            |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|-------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| qlearn/\_\_init\_\_.py          |       13 |        0 |        0 |        0 |    100% |           |
| qlearn/api.py                   |      104 |        9 |       28 |        5 |     89% |78, 85-90, 108, 112, 123, 135-\>137, 160, 177 |
| qlearn/automl.py                |      356 |       79 |       62 |       12 |     78% |63, 136-139, 159-162, 167-174, 187-191, 196-200, 205-216, 240-244, 261-262, 267-277, 282-292, 297-306, 311-315, 326-329, 340-342, 395, 441, 493-495, 502, 509-510, 577, 579-\>582, 589, 614, 616, 620, 646-660, 663, 675-676, 683, 693, 695-702, 710 |
| qlearn/backends/\_\_init\_\_.py |        0 |        0 |        0 |        0 |    100% |           |
| qlearn/backends/cgen.py         |      222 |        7 |       72 |        9 |     95% |115, 124, 184-\>exit, 220-\>224, 222-\>224, 235-236, 271, 323-\>326, 411, 422 |
| qlearn/backends/harness.py      |       67 |       15 |       28 |        5 |     73% |53-\>51, 55-67, 83, 89, 93 |
| qlearn/backends/vhdl.py         |      316 |       33 |       82 |       10 |     89% |124-125, 287-306, 308-319, 349-\>242, 484, 487, 502-\>242, 507-521, 611-\>614, 690, 702 |
| qlearn/cost.py                  |      140 |       17 |       42 |        9 |     85% |91-92, 138, 190-193, 204-205, 207, 215, 217-219, 221-223, 224-\>153 |
| qlearn/ext/\_\_init\_\_.py      |       20 |        3 |        6 |        1 |     85% | 20-21, 35 |
| qlearn/ext/conifer.py           |      145 |       18 |       34 |        9 |     84% |72, 76, 93-94, 97, 154, 170-172, 186-188, 200-201, 213-218, 226, 235-\>238 |
| qlearn/ext/hgq2.py              |      109 |       24 |        8 |        3 |     77% |83-85, 128-131, 144-148, 181-182, 192, 223-230, 233-234, 237-239 |
| qlearn/ext/qkeras\_v3.py        |      301 |      151 |       90 |       10 |     44% |43, 66, 73, 75-81, 93-\>92, 96-\>93, 98, 126-135, 142-152, 172-173, 194, 201-210, 222-242, 259-266, 284-294, 313-409, 500, 510, 513-514, 517, 521, 536-556, 561, 564-570, 574-581, 585-592 |
| qlearn/fixed.py                 |      127 |       11 |       38 |        7 |     87% |44, 46, 67-71, 121, 170, 187, 197 |
| qlearn/ir.py                    |      465 |       34 |       54 |        8 |     92% |37, 39, 43, 55, 96, 109, 121, 126, 139-141, 144, 246, 249, 253, 342-\>344, 348, 351-352, 355, 373, 380, 384, 387, 408, 445, 483-\>exit, 507, 536, 555, 595, 625, 648, 666, 680, 750 |
| qlearn/lower.py                 |      283 |       24 |       82 |       17 |     88% |80, 102, 108, 113-115, 128, 133, 139, 210, 258-\>260, 270, 276, 293, 299, 301, 317, 342-345, 369, 371, 407, 412, 415, 478-\>483 |
| qlearn/nn/\_\_init\_\_.py       |       12 |        0 |        2 |        0 |    100% |           |
| qlearn/nn/build.py              |       89 |       15 |       44 |        8 |     78% |25, 45, 77-79, 83, 131-133, 143-149, 162, 171-178 |
| qlearn/nn/cost.py               |       93 |        4 |       24 |        1 |     94% |32-33, 89-90 |
| qlearn/nn/estimator.py          |      164 |       18 |       38 |       10 |     86% |31, 37, 39, 100, 107, 109-\>111, 140-141, 164-165, 180, 188-190, 218-220, 222, 284-285 |
| qlearn/nn/space.py              |       54 |        4 |       14 |        3 |     90% |48, 59, 64-65 |
| qlearn/nn/spec.py               |      220 |       29 |      108 |       14 |     84% |87-88, 91, 153-162, 169, 172, 202, 230, 264, 280, 282, 294, 304-307, 313, 315, 317, 322, 345, 346-\>348 |
| qlearn/qat.py                   |      141 |       10 |       54 |        7 |     91% |52, 57, 65-68, 76, 95, 138, 184 |
| qlearn/quantize.py              |      103 |        6 |       48 |        5 |     93% |82-87, 143-\>145, 152, 161, 163, 180 |
| **TOTAL**                       | **3544** |  **511** |  **958** |  **153** | **83%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/makoeppel/qlearn/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/makoeppel/qlearn/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/makoeppel/qlearn/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/makoeppel/qlearn/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fmakoeppel%2Fqlearn%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/makoeppel/qlearn/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.