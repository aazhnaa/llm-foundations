#What the model did for prompt 2 (asked or guessed)
-> guessed priority medium
#Whether prompt 3 used two tools
->
#What it said for prompt 4
#That duplicate tickets appear when the same request is sent twice



###day 4:
error handling; Every tool call returns one of these two shapes:
{"ok": True,  "result": ...}
{"ok": False, "error_type": "invalid_arguments", "error": "priority: Input should be 'low', 'medium' or 'high'"}

#types of errors:
- unknown tool eg delete_ticket
- missing argument eg - missing city for weather
- invalid argument eg priority - urgent
- timeout
- tool crash

###day 5
implement error handling 