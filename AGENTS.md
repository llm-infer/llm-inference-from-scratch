# 项目协作准则

## SVG 配图

- 生成或更新 SVG 时，保留 Markdown 中已有的文字和排版。只有用户明确要求修改文案时，才编辑原文。
- 需要在 Markdown 中插图时，只添加必要的图片引用。如果已有引用且路径有效，直接更新对应的 SVG 文件。
- SVG 底部留给图示所需的标签或图例。用户要求补充解释时，把说明写在图外的 Markdown 正文中。

## commit前执行

- 更新README：当markdown新增、文件名、标题更新、文件删除时，同步到README导航里

## push
尝试使用代理push：https_proxy=http://127.0.0.1:1087 git push